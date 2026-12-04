"""Wire-level pieces of Mistral's Voxtral transcription API.

What the service sends and how it fails, kept apart from
:mod:`roomkit.voice.stt.voxtral`, which drives the connection: the language
codes, the file endpoint's answer, and the error shapes of the REST and
WebSocket endpoints. The realtime text is cut into results by
:mod:`roomkit.voice.stt.voxtral_transcript`. The public import path is
``roomkit.voice.stt``.
The rules it shares with the other vendors' protocols are in
:mod:`roomkit.voice.stt._wire`.
"""

from __future__ import annotations

import math
from typing import Any

from roomkit.providers.ai.base import ProviderError
from roomkit.voice.base import SpeakerSegment, TranscriptionResult
from roomkit.voice.stt import _wire

# How this vendor's wire may spell a speaker it could not attribute: the
# provider names them, RoomKit's label rule knows no vendor's (RFC §12.2.3).
UNATTRIBUTED_LABELS = ("unknown", "UU", "PENDING")

REALTIME_PATH = "/v1/audio/transcriptions/realtime"

STREAMING_DELAYS_MS = "80 to 1200, or 2400"
"""The streaming delays the realtime model was trained for: any other value is
refused when the session is configured (measured 2026-10-21)."""

_DONE = "transcription.done"

# 1011 is a server fault and 1013 a rate limit: both are worth a new stream.
_RETRYABLE_CLOSE_CODES = frozenset({1011, 1013})


class VoxtralSTTError(ProviderError):
    """A request Mistral's transcription API refused or failed.

    Attributes:
        code: Mistral's error ``code`` as text (``"1500"`` for an unknown
            model, ``"3051"`` for a refused realtime setting), or the WebSocket
            close code as a string when the service closed without an error
            event.
        error_type: Mistral's error ``type`` as text (``"invalid_model"``),
            when it sent one.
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
        super().__init__(
            message, retryable=retryable, provider="VoxtralSTT", status_code=status_code
        )
        self.code = code
        self.error_type = error_type


def _refused(what: str) -> VoxtralSTTError:
    """The error for what the service sent against its protocol, from the end
    of its message (``"sent a speaker that is no label: ['A']"``)."""
    return VoxtralSTTError(f"VoxtralSTT {what}")


def valid_streaming_delay(delay_ms: int) -> bool:
    """Whether the realtime model takes *delay_ms* (:data:`STREAMING_DELAYS_MS`)."""
    return 80 <= delay_ms <= 1200 or delay_ms == 2400


def language_code(language: str | None) -> str | None:
    """The code the service takes for a BCP-47 *language*: ``"fr-CA"`` -> ``"fr"``.

    Voxtral takes ISO 639-1 codes only and refuses a region (``"fr-CA"``,
    measured 2026-10-21), so the region is dropped. ``None`` keeps automatic
    detection.

    Raises:
        ValueError: The language is not a two-letter code once its region is
            dropped.
    """
    if language is None:
        return None
    code = language.strip().replace("_", "-").split("-")[0].lower()
    if len(code) != 2 or not code.isascii() or not code.isalpha():
        raise ValueError(
            f"Voxtral takes a two-letter ISO 639-1 language code such as 'fr', got {language!r}"
        )
    return code


def is_done(event: dict[str, Any]) -> bool:
    """Whether *event* ends the session: the service then drops the connection."""
    return event.get("type") == _DONE


def rest_result(content: bytes, *, diarized: bool = False) -> TranscriptionResult:
    """The file endpoint's answer ``{text, language, segments, usage}``.

    ``language`` is ``null`` in every answer measured, pinned or detected
    (2026-10-21); it is passed on as the service reports it. A diarized
    answer's segments, a sentence or so each with its speaker and times in
    seconds, become one speaker segment per run of consecutive segments of
    one speaker (RFC §12.2.3); text with no segment is nobody's. Outside
    diarization the segments are not read.

    Raises:
        VoxtralSTTError: The answer is not of that shape: no JSON object,
            segments that are no list, a segment that is no object, or a
            value in it of another kind. The service broke its protocol, and
            no result can be told from the answer.
    """
    body = _wire.answer_object(content, _refused)
    language = body.get("language")
    text = text_of(body.get("text")).strip()
    segments = _speaker_runs(body.get("segments")) if diarized else []
    if diarized and text and not segments:
        segments = [SpeakerSegment(None, text)]
    return TranscriptionResult(
        text=text,
        language=language if isinstance(language, str) and language else None,
        segments=segments,
    )


def _speaker_runs(items: Any) -> list[SpeakerSegment]:
    """The answer's segments that carry words, one per run of a speaker."""
    runs: list[SpeakerSegment] = []
    for segment in _wire.segments(items, _segment, _refused, noun="segment"):
        if runs and runs[-1].speaker == segment.speaker:
            last = runs[-1]
            joined = f"{last.text} {segment.text}"
            end = segment.end_ms or last.end_ms
            runs[-1] = SpeakerSegment(segment.speaker, joined, last.start_ms, end)
        else:
            runs.append(segment)
    return runs


def _segment(item: dict[str, Any]) -> SpeakerSegment:
    """One segment of the answer, ``{text, speaker_id, start, end}``, as it reads."""
    return SpeakerSegment(
        label_of(item.get("speaker_id")),
        text_of(item.get("text")).strip(),
        _ms(item.get("start")),
        _ms(item.get("end")),
    )


def _ms(seconds: Any) -> int | None:
    """An offset the service sent in seconds, in milliseconds; ``None`` for none.

    Raises:
        VoxtralSTTError: It is no finite number of seconds (a text, a bool,
            ``NaN``, or so large its milliseconds overflow a float).
    """
    if seconds is None:
        return None
    if isinstance(seconds, int) and not isinstance(seconds, bool):
        return seconds * 1000
    if isinstance(seconds, float) and math.isfinite(seconds * 1000):
        return round(seconds * 1000)
    raise _refused(f"sent an offset that is no number of seconds: {_wire.shown(seconds)}")


def text_of(value: Any) -> str:
    """A text the service sent, as it came; ``""`` for none (missing or null).

    Raises:
        VoxtralSTTError: It is no text (a number, a list): the service broke
            its protocol, and no text can be told from it.
    """
    return _wire.transcript(value, _refused)


def label_of(value: Any) -> str | None:
    """Voxtral's speaker label as RoomKit carries it (RFC §12.2.3).

    Raises:
        VoxtralSTTError: It is neither text nor a whole number (a list, an
            object): no label can be told from it, and the text of one nested
            deep enough overflows the stack.
    """
    return _wire.label(value, _refused, unattributed=UNATTRIBUTED_LABELS)


def read_event(frame: str | bytes) -> dict[str, Any]:
    """A frame of the realtime session as the event it carries.

    Raises:
        VoxtralSTTError: The frame is no JSON object.
    """
    event = _wire.json_object(frame)
    if event is None:
        raise _refused(f"sent a frame that is no JSON object: {_wire.shown(frame[:200])}")
    return event


def session_of(created: dict[str, Any]) -> dict[str, Any]:
    """The ``session`` object of a ``session.created`` event; empty for none.

    Raises:
        VoxtralSTTError: It is no object.
    """
    session = created.get("session")
    if session is None:
        return {}
    if not isinstance(session, dict):
        raise _refused(f"sent a session that is no object: {_wire.shown(session)}")
    return session


def event_error(event: dict[str, Any]) -> VoxtralSTTError:
    """A realtime ``error`` event, ``{"error": {"message", "code"}}``.

    The service sends one for a setting it refuses, then keeps the session
    open: none of these is worth retrying unchanged. Its values are rendered
    within bounds (:func:`roomkit.voice.stt._wire.shown`): a frame may be
    megabytes long.
    """
    raw = event.get("error")
    error: dict[str, Any] = raw if isinstance(raw, dict) else {}
    code = error.get("code")
    return VoxtralSTTError(
        f"VoxtralSTT error: {_wire.shown(error.get('message') or code or 'unknown error')}",
        code=_wire.cut(code),
    )


def stream_error(exc: Exception) -> VoxtralSTTError:
    """A failed connection, handshake or close, as an exception.

    Retryable unless the service refused: a server fault (1011), a rate limit
    (1013, or HTTP 429 at the upgrade), a 5xx at the upgrade, a timeout, a
    network error, and a connection dropped without a close frame may all work
    on a new stream. A refusal is any other close code or a 4xx at the upgrade
    (401 for a wrong key, 403 with no body for a model the key cannot use).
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
    if status == 403:
        reason += " (is the realtime model id right, and open to this key?)"
    return VoxtralSTTError(
        f"VoxtralSTT stream failed ({label}): {reason}",
        code=str(code) if code is not None else None,
        retryable=retryable,
        status_code=status,
    )


def http_error(response: Any) -> VoxtralSTTError:
    """A REST error body as an exception.

    Mistral answers ``{"object": "error", "message", "type", "code"}``, a
    rejected key ``{"detail": "Invalid API Key"}``, and a refused field
    ``{"detail": [{"msg", "loc"}]}``. Its values are rendered within bounds
    (:func:`roomkit.voice.stt._wire.shown`): a gateway's body may be megabytes
    long.
    """
    body = _wire.json_object(response.content) or {}
    detail = body.get("detail")
    if isinstance(detail, list):
        shown = (_wire.shown(item.get("msg")) for item in detail if isinstance(item, dict))
        detail = "; ".join(shown)
    message = _wire.shown(body.get("message") or detail or response.text)
    status = response.status_code
    return VoxtralSTTError(
        f"VoxtralSTT request failed ({status}): {message}",
        code=_wire.cut(body.get("code")),
        error_type=_wire.cut(body.get("type")),
        retryable=status == 429 or status >= 500,
        status_code=status,
    )
