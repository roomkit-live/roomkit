"""Wire-level pieces of the Meta Muse Voice Transcribe protocol.

What the service sends and how it fails, kept apart from
:mod:`roomkit.voice.stt.meta`, which drives the connection: the event mapping,
the error shapes of the REST and WebSocket endpoints, and the WAV container the
REST endpoint takes. The public import path is ``roomkit.voice.stt``.
"""

from __future__ import annotations

import io
import json
import reprlib
import wave
from dataclasses import dataclass
from typing import Any

from roomkit.providers.ai.base import ProviderError
from roomkit.voice.base import SpeakerSegment, TranscriptionResult, speaker_label

# How this vendor's wire may spell a speaker it could not attribute: the
# provider names them, RoomKit's label rule knows no vendor's (RFC §12.2.3).
_UNATTRIBUTED = ("unknown", "UU", "PENDING")

# 1011 is a server fault ("Max session duration reached" included) and 1013 a
# rate limit: both are worth a new stream. 1008 is a refused request.
_RETRYABLE_CLOSE_CODES = frozenset({1011, 1013})

# An error's value that is no text, as the service or a gateway may send it,
# rendered within bounds: on an 8 MB stack, Python 3.14's parser reads a list
# nested 65,000 deep, and str() overflows the stack from 52,000; str() of a
# list 2 million long builds megabytes to keep 200 characters.
_BOUNDED = reprlib.Repr(maxlevel=6, maxlist=4, maxdict=4, maxstring=200, maxlong=200, maxother=200)

WAV_MIME_TYPES: frozenset[str] = frozenset(
    {"audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave"}
)
"""Media types a ``data:`` URI may declare for a clip: the endpoint takes WAV only."""


def label_of(value: Any) -> str | None:
    """Meta's speaker label as RoomKit carries it (RFC §12.2.3).

    Raises:
        MetaSTTError: It is neither text nor a whole number (a list, an
            object): no label can be told from it, and the text of one nested
            deep enough overflows the stack.
    """
    if value is not None and (isinstance(value, bool) or not isinstance(value, str | int)):
        raise MetaSTTError(f"Meta STT sent a speaker that is no label: {_text(value)}")
    return speaker_label(value, unattributed=_UNATTRIBUTED)


class MetaSTTError(ProviderError):
    """A request the Meta Model API refused or failed.

    Attributes:
        code: Meta's ``error.code`` / ``errorCode`` (e.g.
            ``"billing_not_configured"``), or the WebSocket close code as a
            string when the service closed without an error frame.
        error_type: Meta's ``error.type`` / ``errorType`` (e.g.
            ``"billing_error"``), when it sent one.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        error_type: str | None = None,
        retryable: bool = False,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message, retryable=retryable, provider="MetaSTT", status_code=status_code)
        self.code = code
        self.error_type = error_type


@dataclass
class _TurnMarks:
    speaker: str | None = None
    start_ms: int | None = None
    end_ms: int | None = None
    ended: bool = False


class Turns:
    """What a ``DIARIZATION`` stream has said about its turns, by ``turnId``.

    A turn's events are ``speechStart``, partials, ``speaker``, ``speechEnd``,
    ``speechComplete`` (observed on every turn on 2026-09-27). The ``speaker``
    event carries no ``turnId``: it labels the oldest turn that has started and
    not ended, because it arrives just before that turn's ``speechEnd`` and
    turns end in order. A change of voice ends a turn without a pause, so the
    next turn may start before the previous one completes; keying by
    ``turnId`` keeps each label and offset on its own turn. The offsets are
    where the service had got to in the stream when it signalled the turn's
    start and end.
    """

    def __init__(self) -> None:
        self._turns: dict[Any, _TurnMarks] = {}

    def observe(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "speechStart":
            self._turns[event.get("turnId")] = _TurnMarks(
                start_ms=_offset(event.get("audioProcessedMs"))
            )
        elif kind == "speaker":
            open_turn = next((t for t in self._turns.values() if not t.ended), None)
            if open_turn is not None:
                open_turn.speaker = label_of(event.get("label"))
        elif kind == "speechEnd":
            marks = self._turns.get(event.get("turnId"))
            if marks is not None:
                marks.end_ms, marks.ended = _offset(event.get("audioProcessedMs")), True

    def close(self, event: dict[str, Any], text: str) -> SpeakerSegment:
        """The turn ``event`` completes, as a segment; its marks are dropped.

        A completion without a known ``turnId`` takes the oldest open turn, and
        a turn nothing was recorded for is unattributed rather than guessed.
        """
        marks = self._turns.pop(event.get("turnId"), None)
        if marks is None and self._turns:
            marks = self._turns.pop(next(iter(self._turns)))
        marks = marks or _TurnMarks()
        return SpeakerSegment(marks.speaker, text, marks.start_ms, marks.end_ms)


def to_result(event: dict[str, Any], turns: Turns | None = None) -> TranscriptionResult | None:
    """Map one server event to a result, ``None`` for the ones RoomKit ignores.

    One mapping serves every mode, as observed on the live service: in
    ``ENDPOINTING`` and ``DIARIZATION`` a turn's final is ``speechComplete``
    and the stream ends on an *empty* ``transcript`` marked final; in
    ``PUSH_TO_TALK`` there is no ``speechComplete`` and the final is that
    ``transcript``, with the text. ``speechEnd`` precedes ``speechComplete``.

    Pass ``turns`` on a ``DIARIZATION`` stream: it follows the turns under way,
    and each final then carries its turn as its one speaker segment.

    Raises:
        MetaSTTError: The event is an error, its transcript is no text, its
            speaker no label, or its offset no whole number.
    """
    kind = event.get("type")
    if kind == "error":
        raise event_error(event)
    if turns is not None:
        turns.observe(event)
    if kind == "speechStart":
        return TranscriptionResult(text="", is_final=False, is_speech_start=True)
    if kind not in ("transcript", "speechComplete"):
        return None
    text = _transcript(event.get("transcript"))
    if kind == "speechComplete" and turns is not None:
        # Closed even when empty, so its label cannot drift onto a later turn.
        segment = turns.close(event, text)
        return TranscriptionResult(text=text, segments=[segment]) if text else None
    if not text:
        return None
    is_final = kind == "speechComplete" or bool(event.get("final"))
    if is_final and turns is not None:
        return TranscriptionResult(text=text, segments=[SpeakerSegment(None, text)])
    return TranscriptionResult(text=text, is_final=is_final)


def rest_result(content: bytes, *, diarized: bool) -> TranscriptionResult:
    """The REST answer ``{transcript, turns: [{speaker, transcript, startMs, endMs}]}``.

    Turns become speaker segments when the request asked for ``DIARIZATION``;
    in the other modes the service answers no speaker, none is invented, and
    the turns are not read.

    Raises:
        MetaSTTError: The answer is not of that shape: no JSON object, turns
            that are no list, a turn that is no object, or a value in it of
            another kind. The service broke its protocol, and no result can be
            told from the answer.
    """
    body = _json_object(content)
    if body is None:
        shown = content[:200].decode("utf-8", "replace")
        raise MetaSTTError(f"Meta STT answered no JSON object: {_text(shown)}")
    text = _transcript(body.get("transcript"))
    if not diarized:
        return TranscriptionResult(text=text)
    segments = _segments(body.get("turns"))
    if text and not segments:
        # Every diarized final names its segments (RFC §12.2.3): text the
        # service answered with no turn is attributed to nobody, not dropped.
        segments = [SpeakerSegment(None, text)]
    return TranscriptionResult(text=text, segments=segments)


def _segments(turns: Any) -> list[SpeakerSegment]:
    """The REST answer's turns that carry words, as speaker segments.

    Each turn is checked whole, so one without words is dropped only once it
    is of the documented shape.
    """
    if turns is None:
        return []
    if not isinstance(turns, list):
        raise MetaSTTError(f"Meta STT sent turns that are no list: {_text(turns)}")
    segments: list[SpeakerSegment] = []
    for turn in turns:
        if not isinstance(turn, dict):
            raise MetaSTTError(f"Meta STT sent a turn that is no object: {_text(turn)}")
        segment = SpeakerSegment(
            label_of(turn.get("speaker")),
            _transcript(turn.get("transcript")),
            _offset(turn.get("startMs")),
            _offset(turn.get("endMs")),
        )
        if segment.text:
            segments.append(segment)
    return segments


def _offset(value: Any) -> int | None:
    """An offset in milliseconds the service sent; ``None`` for none.

    Raises:
        MetaSTTError: It is no whole number.
    """
    if value is None or (isinstance(value, int) and not isinstance(value, bool)):
        return value
    raise MetaSTTError(f"Meta STT sent an offset that is no whole number: {_text(value)}")


def _transcript(value: Any) -> str:
    """A transcript the service sent, stripped; ``""`` for none.

    Raises:
        MetaSTTError: It is no text (a number, a list): the service broke its
            protocol, and no text can be told from it.
    """
    if value is None:
        return ""
    if not isinstance(value, str):
        raise MetaSTTError(f"Meta STT sent a transcript that is no text: {_text(value)}")
    return value.strip()


def read_event(frame: str | bytes) -> dict[str, Any]:
    """A text frame of the stream as the event it carries.

    Raises:
        MetaSTTError: The frame is no JSON object.
    """
    event = _json_object(frame)
    if event is None:
        raise MetaSTTError(f"Meta STT sent a frame that is no JSON object: {frame[:200]!r}")
    return event


def event_error(event: dict[str, Any]) -> MetaSTTError:
    """The error frame the service sends before closing a refused stream.

    Its texts are cut to 200 characters, as any frame's: a frame may be
    megabytes long.
    """
    message = _text(event.get("message") or "unknown error")
    return MetaSTTError(
        f"Meta STT error: {message}",
        code=_cut(event.get("errorCode")),
        error_type=_cut(event.get("errorType")),
    )


def _cut(value: Any) -> str | None:
    """A value the service sent, as :func:`_text`; ``None`` as it is."""
    return None if value is None else _text(value)


def _text(value: Any) -> str:
    """A value the service sent, as a text of at most 200 characters: a text
    cut, any other value (a number, a list) rendered within bounds, then cut."""
    return (value if isinstance(value, str) else _BOUNDED.repr(value))[:200]


def stream_error(exc: Exception) -> MetaSTTError:
    """A failed connection, handshake or close, as an exception.

    Retryable unless the service refused: a server fault (1011), a rate limit
    (1013, or HTTP 429 at the upgrade), a 5xx at the upgrade, a timeout, a
    network error, and a connection dropped without a close frame may all work
    on a new stream. A refusal is a close code (1008) or a 4xx at the upgrade.
    """
    received = getattr(exc, "rcvd", None)
    code = getattr(received, "code", None)
    status = getattr(getattr(exc, "response", None), "status_code", None)
    # Only websockets' ConnectionClosed carries ``rcvd``, and ``None`` there
    # means the peer vanished without a close frame, not that it refused.
    dropped = hasattr(exc, "rcvd") and received is None
    retryable = (
        code in _RETRYABLE_CLOSE_CODES
        or dropped
        or (status is not None and (status == 429 or status >= 500))
        or isinstance(exc, TimeoutError | OSError)
    )
    label = code if code is not None else status if status is not None else type(exc).__name__
    reason = getattr(received, "reason", "") or str(exc) or type(exc).__name__
    return MetaSTTError(
        f"Meta STT stream failed ({label}): {reason}",
        code=str(code) if code is not None else None,
        retryable=retryable,
        status_code=status,
    )


def http_error(response: Any) -> MetaSTTError:
    """A REST error body, ``{"error": {"code", "type", "message"}}``, as an exception.

    A body of another shape, such as ``{"error": "text"}`` from a gateway in
    front of the service, still makes this error, with the text it carries.
    """
    error = _error_object(response)
    status = response.status_code
    # Bounded as a frame's texts are: a gateway's body may be megabytes long.
    message = _text(error.get("message") or response.text)
    return MetaSTTError(
        f"Meta STT request failed ({status}): {message}",
        code=_cut(error.get("code")),
        error_type=_cut(error.get("type")),
        retryable=status == 429 or status >= 500,
        status_code=status,
    )


def _error_object(response: Any) -> dict[str, Any]:
    """The body's ``error`` object; ``{"message": text}`` for a bare text, else empty."""
    error = (_json_object(response.content) or {}).get("error")
    if isinstance(error, str):
        return {"message": error}
    return error if isinstance(error, dict) else {}


def _json_object(text: str | bytes) -> dict[str, Any] | None:
    """*text* read as a JSON object; ``None`` for anything else, a value
    nested deeper than the parser recurses included."""
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def read_wav(data: bytes) -> tuple[bytes, int, int, int]:
    """``(pcm, sample_rate, channels, sample_width)`` of a WAV file.

    Raises:
        ValueError: If *data* is not a PCM WAV file.
    """
    try:
        with wave.open(io.BytesIO(data), "rb") as reader:
            pcm = reader.readframes(reader.getnframes())
            return pcm, reader.getframerate(), reader.getnchannels(), reader.getsampwidth()
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"not a PCM WAV file: {exc}") from exc


def wav_bytes(pcm: bytes, sample_rate: int) -> bytes:
    """Mono 16-bit PCM wrapped in a WAV container — the only upload format taken."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(pcm)
    return buffer.getvalue()
