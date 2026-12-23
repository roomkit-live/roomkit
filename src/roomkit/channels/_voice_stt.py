"""VoiceChannel mixin — STT streaming and speech processing."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import time
from collections.abc import AsyncIterator, Coroutine
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from roomkit import _clock
from roomkit.channels._room_hooks import RoomHooks
from roomkit.channels._voice_batch import BatchBuffer, context_pcm
from roomkit.channels._voice_speakers import (
    PipelineSpeakerTally,
    SpeakerAttribution,
    SpeakerTracker,
    claimed_speaker,
)
from roomkit.core.task_utils import cancel_and_wait
from roomkit.models.enums import HookTrigger
from roomkit.telemetry.base import Attr, SpanKind, TelemetryProvider
from roomkit.telemetry.noop import NoopTelemetryProvider
from roomkit.telemetry.redaction import log_content, redact
from roomkit.voice.audio_frame import AudioFrame
from roomkit.voice.base import AudioChunk, SpeakerSegment, TranscriptionResult
from roomkit.voice.events import SpeakerChangeEvent, TranscriptionEvent
from roomkit.voice.interruption import echoes, echoes_nearly
from roomkit.voice.stt._utterance import Utterance
from roomkit.voice.stt.base import diarizes, keeps_stream, requires_stream_end
from roomkit.voice.utils import pcm16_rms

_NOOP = NoopTelemetryProvider()

_ECHO_VERDICT_GRACE_S = 10.0
"""How long after its response ends an echo verdict still holds: an STT may
close the echo's utterance seconds later (Meta's final came 5.5 s after)."""

if TYPE_CHECKING:
    import threading
    from concurrent.futures import Future

    from roomkit.channels._voice_turn import DueTranscript
    from roomkit.core.framework import RoomKit
    from roomkit.models.channel import ChannelBinding
    from roomkit.voice.backends.base import VoiceBackend
    from roomkit.voice.base import VoiceSession
    from roomkit.voice.pipeline.config import AudioPipelineConfig
    from roomkit.voice.pipeline.engine import AudioPipeline
    from roomkit.voice.pipeline.offload import InboundFrameOffload
    from roomkit.voice.pipeline.turn.base import TurnEntry
    from roomkit.voice.stt.base import DiarizationSession, STTProvider
    from roomkit.voice.stt.language import STTLanguageLock
    from roomkit.voice.tts.context import TTSContextStore

    from .voice import TTSPlaybackState, _STTStreamState

logger = logging.getLogger("roomkit.voice")


def _transcription_event(
    session: VoiceSession, text: str, language: str | None, speaker: SpeakerAttribution | None
) -> TranscriptionEvent:
    """The ON_TRANSCRIPTION event, with who said ``text`` when it is known."""
    return TranscriptionEvent(
        session=session,
        text=text,
        language=language,
        speaker=speaker.label if speaker else None,
        speaker_epoch=speaker.epoch if speaker else None,
        sender_name=speaker.sender_name if speaker else None,
    )


def _with_hook_attribution(
    speaker: SpeakerAttribution | None, hook_event: Any
) -> SpeakerAttribution | None:
    """The attribution with the name and the participant an ON_TRANSCRIPTION
    hook gave, each where it gave one; none for words no speaker was
    attributed to, whatever the hook gave (:func:`_note_unattributed`)."""
    if speaker is None:
        _note_unattributed(hook_event)
        return None
    if not isinstance(hook_event, TranscriptionEvent):
        return speaker
    renamed = bool(hook_event.sender_name) and hook_event.sender_name != speaker.sender_name
    return dataclasses.replace(
        speaker,
        sender_name=hook_event.sender_name if renamed else speaker.sender_name,
        named=speaker.named or renamed,
        participant_id=hook_event.participant_id or speaker.participant_id,
    )


def _note_unattributed(hook_event: Any) -> None:
    """Log the participant or the name an ON_TRANSCRIPTION hook gave words no
    speaker was attributed to: the hook's attribution is read only with a
    speaker's (RFC §12.2.3), so the words stay the session participant's, and
    an integrator whose hook seems ignored learns why."""
    if isinstance(hook_event, TranscriptionEvent) and (
        hook_event.participant_id or hook_event.sender_name
    ):
        logger.debug(
            "ON_TRANSCRIPTION attribution unused for session %s: no speaker was "
            "attributed to the words",
            hook_event.session.id,
        )


class _SpeechEndedError(Exception):
    """Raised to an adapted stream from its input when its speech ends: its
    previews stop, a preview decode under way ends, and it makes no complete
    pass of its own beside the channel's (RFC §12.2)."""


_PREVIEWS_STOP = object()
"""The queue item that ends an adapted stream's input with :class:`_SpeechEndedError`."""


_CARRY_OVER_MAX_S = 5.0
"""Audio carried from one continuous STT stream into the next at most (RFC
§12.2): a reconnect that waits on a silent service gathers a backlog the next
stream's service may refuse (Meta: 7 s at once), and speech older than this is
past answering anyway."""


def _frame_us(frame: AudioFrame) -> int:
    """Microseconds of audio in *frame*."""
    per_second = frame.sample_width * frame.channels * frame.sample_rate
    return round(len(frame.data) * 1_000_000 / per_second)


def _duration(chunk: AudioChunk) -> float:
    """Seconds of 16-bit PCM in ``chunk``."""
    return len(chunk.data) / (2 * max(chunk.channels, 1) * chunk.sample_rate)


def _carry_over(old: asyncio.Queue[Any], new: asyncio.Queue[Any]) -> float:
    """Move what *old* holds into *new*, keeping the most recent
    ``_CARRY_OVER_MAX_S`` of audio; the seconds dropped."""
    held: list[Any] = []
    while not old.empty():
        held.append(old.get_nowait())
    excess = sum(_duration(item) for item in held if item is not None) - _CARRY_OVER_MAX_S
    dropped = 0.0
    # The tolerance keeps a float sum of chunk durations from dropping one too many.
    while held and dropped < excess - 1e-6:
        item = held.pop(0)
        if item is not None:
            dropped += _duration(item)
    for item in held:
        new.put_nowait(item)
    return dropped


def _segments_of(result: TranscriptionResult) -> list[SpeakerSegment]:
    """A diarizing STT's final as segments; text it gave none for is nobody's.

    The provider contract says every final carries its segments (RFC §12.2.3);
    a provider that breaks it loses no words, they reach the room unattributed.
    """
    return result.segments or [SpeakerSegment(None, result.text)]


def _extract_transcription_text(hook_event: Any, original: str) -> str:
    """Extract text from an ON_TRANSCRIPTION hook result: a modify returns
    a ``TranscriptionEvent``, the trigger's type (RFC §9.3)."""
    if isinstance(hook_event, TranscriptionEvent):
        return hook_event.text
    return original


async def _await_stream_end(task: asyncio.Task[Any], session_id: str) -> None:
    """Give an STT stream up to 5 s to end, then cancel it.

    ``asyncio.wait``, not ``wait_for``: the stream task ends quietly when it
    is cancelled, so under ``wait_for`` a cancellation of the caller read as
    a normal end and the turn went on.
    """
    try:
        _, pending = await asyncio.wait({task}, timeout=5.0)
    except asyncio.CancelledError:
        # The stream does not outlive its caller, and ends before it moves on
        await cancel_and_wait(task, log_errors_to=logger)
        raise
    if pending:
        logger.warning("STT stream timeout for %s, cancelling it", session_id)
    await cancel_and_wait(task)


@runtime_checkable
class STTHost(Protocol):
    """Contract: capabilities a host class must provide for VoiceSTTMixin.

    Every attribute listed here is initialized by ``VoiceChannel.__init__``.

    Attributes:
        channel_id: Unique identifier for this channel instance.
        _framework: Reference to the owning RoomKit framework (None before registration).
        _stt: Speech-to-text provider (None when not configured).
        _backend: The voice backend transport (None before configuration).
        _pipeline: The audio processing pipeline (None when no pipeline).
        _pipeline_config: Audio pipeline configuration (None when no pipeline).
        _session_bindings: Map of session ID to (room_id, binding) pairs.
        _playing_sessions: Active TTS playback states per session.
        _playback_done_events: Signals that send_audio() has returned for a session.
        _last_tts_ended_at: Monotonic timestamp of last TTS completion per session.
        _stt_streams: Active STT stream states per session.
        _stt_languages: STT language chosen per session (absent = provider default).
        _stt_language_lock: Policy choosing the session language, or None.
        _tts_context: Per-session dialogue for a context-aware TTS (None when unused).
        _continuous_stt: Whether continuous STT mode is enabled.
        _batch_mode: Whether batch STT mode is enabled.
        _batch_audio_buffers: Accumulated audio per session for batch transcription.
        _pending_turns: Accumulated turn entries per session, awaiting turn completion.
        _pending_audio: Accumulated raw audio per session for audio-native turn detectors.
        _debug_frame_count: Counter for RMS debug logging.
        _barge_in_energy_count: Consecutive high-energy frame count per session.
        _barge_in_energy_audio_us: Audio of those frames per session (microseconds).
        _scheduled_tasks: Set of background tasks for lifecycle management.
        _state_lock: Threading lock protecting shared mutable state.
        _interruption_handler: Strategy for handling barge-in interruptions.
    """

    channel_id: str
    _framework: RoomKit | None
    _segmented_diarization: bool
    _passage_sessions: dict[str, PassageBinding]
    _stt: STTProvider | None
    _backend: VoiceBackend | None
    _pipeline: AudioPipeline | None
    _pipeline_config: AudioPipelineConfig | None
    _session_bindings: dict[str, tuple[str, ChannelBinding]]
    _playing_sessions: dict[str, TTSPlaybackState]
    _playback_done_events: dict[str, asyncio.Event]
    _last_tts_ended_at: dict[str, float]
    _stt_streams: dict[str, _STTStreamState]
    _stt_languages: dict[str, str]
    _stt_language_lock: STTLanguageLock | None
    _tts_context: TTSContextStore | None
    _continuous_stt: bool
    _batch_mode: bool
    _inbound_offload: InboundFrameOffload | None
    _event_loop: asyncio.AbstractEventLoop | None
    _batch_audio_buffers: dict[str, BatchBuffer]
    _pending_turns: dict[str, list[TurnEntry]]
    _pending_audio: dict[str, bytearray]
    _debug_frame_count: int
    _barge_in_energy_count: dict[str, int]
    _barge_in_energy_audio_us: dict[str, int]
    _speech_started_at: dict[str, float]
    _speech_heard_us: dict[str, int]
    _segment_reply: dict[str, Any]
    _burst_words: dict[str, str]
    _burst_backchannel: dict[str, str]
    _burst_pending: dict[str, str]
    _echo_bursts: dict[str, TTSPlaybackState]
    _voices_heard_alone: dict[str, set[str]]
    _speaker_trackers: dict[str, SpeakerTracker]
    _transcript_locks: dict[str, asyncio.Lock]
    _pipeline_speaker_tally: PipelineSpeakerTally | None
    _scheduled_tasks: set[asyncio.Task[Any]]
    _state_lock: threading.Lock
    _interruption_handler: Any  # InterruptionHandler


@dataclasses.dataclass(eq=False)
class PassageBinding:
    session: VoiceSession
    recognizer: DiarizationSession
    tasks: set[asyncio.Task[Any]] = dataclasses.field(default_factory=set)

    def cancel(self) -> None:
        for task in tuple(self.tasks):
            task.get_loop().call_soon_threadsafe(task.cancel)


class VoiceSTTMixin:
    """STT streaming and speech-processing helpers for VoiceChannel.

    Host contract: :class:`STTHost`.
    """

    # -- attributes provided by VoiceChannel.__init__ (see STTHost) --
    channel_id: str
    _framework: RoomKit | None
    _segmented_diarization: bool
    _passage_sessions: dict[str, PassageBinding]
    _stt: STTProvider | None
    _backend: VoiceBackend | None
    _pipeline: AudioPipeline | None
    _pipeline_config: AudioPipelineConfig | None
    _session_bindings: dict[str, tuple[str, ChannelBinding]]
    _playing_sessions: dict[str, TTSPlaybackState]
    _playback_done_events: dict[str, asyncio.Event]
    _last_tts_ended_at: dict[str, float]
    _stt_streams: dict[str, _STTStreamState]
    _stt_languages: dict[str, str]
    _stt_language_lock: STTLanguageLock | None
    _tts_context: TTSContextStore | None
    _continuous_stt: bool
    _batch_mode: bool
    _inbound_offload: InboundFrameOffload | None
    _event_loop: asyncio.AbstractEventLoop | None
    _batch_audio_buffers: dict[str, BatchBuffer]
    _pending_turns: dict[str, list[TurnEntry]]
    _pending_audio: dict[str, bytearray]
    _debug_frame_count: int
    _barge_in_energy_count: dict[str, int]
    _barge_in_energy_audio_us: dict[str, int]
    _speech_started_at: dict[str, float]
    _speech_heard_us: dict[str, int]
    _segment_reply: dict[str, Any]
    _burst_words: dict[str, str]
    _burst_backchannel: dict[str, str]
    _burst_pending: dict[str, str]
    _echo_bursts: dict[str, TTSPlaybackState]
    _voices_heard_alone: dict[str, set[str]]
    _speaker_trackers: dict[str, SpeakerTracker]
    _transcript_locks: dict[str, asyncio.Lock]
    _pipeline_speaker_tally: PipelineSpeakerTally | None
    _scheduled_tasks: set[asyncio.Task[Any]]
    _state_lock: Any  # threading.Lock — see STTHost
    _interruption_handler: Any  # InterruptionHandler — see STTHost

    # -- cross-mixin methods (annotated as Any to avoid MRO shadowing) --
    _schedule: Any  # see STTHost — VoiceChannel._schedule
    _fire_partial_transcription_hook: Any  # see STTHost — VoiceHooksMixin
    _handle_barge_in: Any  # see STTHost — VoiceChannel._handle_barge_in
    _judge_barge_in: Any  # see STTHost — VoiceChannel._judge_barge_in
    _judge_segment_over_reply: Any  # VoiceChannel._judge_segment_over_reply
    _echo_guard_open: Any  # see STTHost — VoiceChannel._echo_guard_open
    _evaluate_turn: Any  # see STTHost — VoiceTurnMixin._evaluate_turn
    _route_text: Any  # see STTHost — VoiceTurnMixin._route_text
    _supersede_unheard_turn: Any  # VoiceTurnMixin._supersede_unheard_turn
    _release_unheard_turn: Any  # VoiceTurnMixin._release_unheard_turn
    _expect_transcript: Any  # VoiceTurnMixin._expect_transcript
    _run_ordered_voice_hook: Any  # VoiceHooksMixin
    _fire_speech_start_hooks: Any  # see STTHost — VoiceHooksMixin
    _resolve_session_backend: Any  # see STTHost — VoiceChannel._resolve_session_backend
    _broadcast_bridge_transcription: Any  # see STTHost — VoiceChannel
    _task_done: Any  # see STTHost — VoiceChannel._task_done
    _pipeline_audio_rate: Any  # see STTHost — VoicePipelineMixin
    _on_held_transcript: Any  # see STTHost — VoiceChannel._on_held_transcript
    _on_turn_transcript: Any  # VoiceChannel._on_turn_transcript
    _is_held_for_transcript: Any  # see STTHost — VoiceChannel
    _fire_backchannel_hook: Any  # see STTHost — VoiceHooksMixin
    _fire_speaker_change_event: Any  # VoiceHooksMixin

    # -----------------------------------------------------------------
    # Per-session STT language
    # -----------------------------------------------------------------

    def _stt_call_kwargs(self, session_id: str) -> dict[str, Any]:
        """``language=`` for a provider call — only when one is chosen for the
        session and the provider honours it; otherwise the call is unchanged."""
        # getattr: a duck-typed provider on the older contract has no flag
        if self._stt is None or not getattr(self._stt, "supports_language_override", False):
            return {}
        with self._state_lock:
            language = self._stt_languages.get(session_id)
        return {"language": language} if language else {}

    def _store_stt_language(self, session_id: str, language: str | None) -> bool:
        """Record the session's language; return whether it changed."""
        with self._state_lock:
            current = self._stt_languages.get(session_id)
            if language is None:
                self._stt_languages.pop(session_id, None)
            else:
                self._stt_languages[session_id] = language
        if current == language:
            return False
        logger.info(
            "STT language for session %s: %s -> %s",
            session_id,
            current or "default",
            language or "default",
        )
        return True

    def _restart_continuous_stt_cycle(self, session_id: str) -> None:
        """End the current continuous cycle so the loop reconnects.

        The sentinel goes to the queue the loop is reading right now; the
        next cycle opens with whatever language is set by then, and the
        frames buffered in between are carried over as on every reconnect.
        """
        state = self._stt_streams.get(session_id)
        if state is None or state.cancelled:
            return
        with contextlib.suppress(asyncio.QueueFull):
            state.queue.put_nowait(None)

    def _observe_stt_language(
        self, session: VoiceSession, result: TranscriptionResult, *, restart: bool = True
    ) -> None:
        """Feed a final result to the language lock and apply its decision.

        ``restart=False`` is for the continuous loop, which reconnects on its
        own after a final — ending the cycle a second time would only add an
        empty one.
        """
        lock = self._stt_language_lock
        if lock is None:
            return
        target = lock.observe(session.id, result)
        if not self._store_stt_language(session.id, target):
            return
        if restart and self._continuous_stt:
            self._restart_continuous_stt_cycle(session.id)

    # -----------------------------------------------------------------
    # VAD-driven STT streaming
    # -----------------------------------------------------------------

    # Safety cap: ~2MB — prevents unbounded memory growth if flush fails
    _MAX_STT_BUFFER_BYTES = 10 * 6400  # 10x normal buffer (~2MB at 16kHz mono 16-bit)

    def _on_pipeline_speech_frame(self, session: VoiceSession, frame: AudioFrame) -> None:
        """Handle processed audio frame during speech — feed to STT stream.

        Frames are buffered (~200ms) before being sent to the queue to
        avoid per-frame resampling artifacts in providers that resample
        (e.g. 16kHz -> 24kHz).
        """
        from .voice import _STT_STREAM_BUFFER_BYTES

        over_reply = None
        with self._state_lock:
            # The segment's sustained speech (RFC §12.3.13, §12.6).
            if session.id in self._speech_heard_us:
                reply = self._audible_reply(session.id)
                if reply is not None and self._segment_reply.get(session.id) is not reply:
                    # A reply started while the segment is under way: the
                    # segment is speech over it, counted from the reply's
                    # start (HITL df02547c).
                    self._segment_reply[session.id] = reply
                    self._speech_heard_us[session.id] = 0
                    over_reply = reply
                self._speech_heard_us[session.id] += _frame_us(frame)
        if over_reply is not None:
            self._judge_segment_over_reply(session, over_reply)
        stream_state = self._stt_streams.get(session.id)
        if stream_state is None or stream_state.cancelled:
            return
        stream_state.frame_buffer.extend(frame.data)
        stream_state.frame_buffer_rate = frame.sample_rate
        if len(stream_state.frame_buffer) >= _STT_STREAM_BUFFER_BYTES:
            self._flush_stt_buffer(stream_state, session.id)
        # Safety cap: if buffer exceeds max, force flush + warn
        if len(stream_state.frame_buffer) >= self._MAX_STT_BUFFER_BYTES:
            logger.warning("STT buffer overflow for session %s, forcing flush", session.id)
            self._flush_stt_buffer(stream_state, session.id)

    def _flush_stt_buffer(self, state: _STTStreamState, session_id: str) -> None:
        """Flush buffered audio frames to the STT stream queue."""
        if not state.frame_buffer:
            return
        from roomkit.voice.base import AudioChunk as OutChunk

        chunk = OutChunk(
            data=bytes(state.frame_buffer),
            sample_rate=state.frame_buffer_rate,
        )
        state.frame_buffer.clear()
        try:
            state.queue.put_nowait(chunk)
        except asyncio.QueueFull:
            # Drop the oldest chunk to make room for fresher audio
            with contextlib.suppress(asyncio.QueueEmpty):
                state.queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                state.queue.put_nowait(chunk)
            logger.warning("STT queue full for session %s, dropped oldest chunk", session_id)

    def _start_stt_stream(
        self,
        session: VoiceSession,
        room_id: str,
        pre_roll: bytes | None = None,
    ) -> None:
        """Start a streaming STT session.

        Args:
            pre_roll: Pre-speech audio from the VAD buffer.  Sent as the
                first chunk so the STT provider receives the full utterance
                including audio captured before SPEECH_START fired.
        """
        from .voice import _STTStreamState

        # Cancel any existing stream for this session
        self._cancel_stt_stream(session.id)
        logger.debug("Starting STT stream for session %s", session.id)

        queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=500)

        # Seed the queue with pre-roll audio so the first word isn't lost
        if pre_roll:
            from roomkit.voice.base import AudioChunk as OutChunk

            sample_rate = self._pipeline_audio_rate(session)
            logger.debug(
                "STT stream pre-roll: %d bytes, sample_rate=%d",
                len(pre_roll),
                sample_rate,
            )
            queue.put_nowait(OutChunk(data=pre_roll, sample_rate=sample_rate))

        async def audio_gen() -> AsyncIterator[AudioChunk]:
            while True:
                chunk = await queue.get()
                if chunk is None:
                    return
                if chunk is _PREVIEWS_STOP:
                    raise _SpeechEndedError
                yield chunk

        async def consume(state: _STTStreamState) -> None:
            try:
                if self._stt is None:
                    raise RuntimeError("STT provider not configured")
                # Closed before the task ends, wherever it stops: a cancelled
                # adapter cuts its decode under way there, not later.
                results = aiter(
                    self._stt.transcribe_stream(audio_gen(), **self._stt_call_kwargs(session.id))
                )
                try:
                    await self._consume_stt_results(session, room_id, state, results)
                finally:
                    if (close := getattr(results, "aclose", None)) is not None:
                        await close()
            except asyncio.CancelledError:
                state.cancelled = True
            except _SpeechEndedError:
                pass
            except Exception:
                logger.exception("STT stream error for session %s", session.id)
                state.error = True

        state = _STTStreamState(queue=queue, previews_only=requires_stream_end(self._stt))
        self._stt_streams[session.id] = state
        try:
            loop = asyncio.get_running_loop()
            state.task = loop.create_task(consume(state), name=f"stt_stream:{session.id}")
            state.task.add_done_callback(self._task_done)
            self._scheduled_tasks.add(state.task)
        except RuntimeError:
            self._stt_streams.pop(session.id, None)

    async def _consume_stt_results(
        self,
        session: VoiceSession,
        room_id: str,
        state: _STTStreamState,
        results: AsyncIterator[TranscriptionResult],
    ) -> None:
        """Keep a stream's transcripts on *state* and hand them on as they come."""
        async for result in results:
            if state.cancelled:
                return
            if result.is_final and result.text.strip():
                state.final_text = result.text
                state.final_result = result
            elif result.is_final and not result.is_speech_start:
                # A blank final withdraws the preview.
                state.partial_text = state.partial_result = None
            elif not result.is_final and result.text:
                state.partial_text = result.text
                state.partial_result = result
                # A held segment is not a turn yet: its words reach
                # no hook unless they cut in.
                if not self._is_held_for_transcript(session.id):
                    await self._fire_partial_transcription_hook(session, result, room_id)
            if result.text:
                # A segment SEMANTIC holds during playback is judged
                # on its words as they come (RFC §12.3.13), and so is
                # one that is the user's turn over a reply that
                # started while it was under way (RK-12.6-021).
                self._on_held_transcript(session, room_id, result.text, final=result.is_final)
                self._on_turn_transcript(session, room_id, result.text, final=result.is_final)

    def _end_stt_stream(self, session_id: str) -> _STTStreamState | None:
        """End a segment's STT stream: its last audio, then the end of input.

        The state leaves the table now, so a SPEECH_START right after starts a
        stream of its own; the caller collects the final transcript from it.
        An adapted stream is stopped instead: the caller confirms the segment
        with a complete recognition (:meth:`_previews_ended`).
        """
        state = self._stt_streams.pop(session_id, None)
        if state is not None and state.previews_only:
            # Its previews stop with the speech, the hooks they are handed
            # to finishing; no end of input, so no complete pass of its own.
            try:
                state.queue.put_nowait(_PREVIEWS_STOP)
            except asyncio.QueueFull:
                logger.warning("STT stream queue full on stop for %s: cut", session_id)
                if state.task is not None:
                    state.task.cancel()
        elif state is not None:
            self._flush_stt_buffer(state, session_id)
            try:
                state.queue.put_nowait(None)
            except asyncio.QueueFull:
                logger.warning("STT stream queue full on sentinel for %s", session_id)
        return state

    def _cancel_stt_stream(self, session_id: str) -> None:
        """Cancel an active streaming STT session."""
        state = self._stt_streams.pop(session_id, None)
        if state is None:
            return
        state.cancelled = True

        # Send sentinel to the current queue.  In continuous mode the queue
        # may be replaced on each reconnect cycle, so we must signal the
        # queue that ``run_continuous`` is actually reading from *right now*.
        with contextlib.suppress(asyncio.QueueFull):
            state.queue.put_nowait(None)
        if state.task is not None:
            state.task.cancel()

    # -----------------------------------------------------------------
    # Continuous STT (no local VAD — provider handles endpointing)
    # -----------------------------------------------------------------

    # Post-denoiser barge-in: detect user speaking during TTS playback.
    # After AEC + denoiser the audio contains only the user's voice —
    # echo and noise are stripped.  A simple absolute RMS threshold
    # reliably detects speech without false triggers from playback.
    _BARGE_IN_RMS_THRESHOLD = 200.0  # absolute RMS floor (post-denoiser)
    _BARGE_IN_FRAMES_REQUIRED = 5  # ~100ms at 20ms frames

    def _check_energy_barge_in(
        self,
        session: VoiceSession,
        frame: AudioFrame,
        playback: TTSPlaybackState,
    ) -> None:
        """Detect barge-in from post-denoiser audio during TTS playback.

        After AEC + denoiser the signal only contains the user's voice —
        echo and noise are stripped.  A simple absolute RMS threshold
        reliably detects speech without false triggers from playback.
        """
        # A barge-in already owns this playback: nothing is left to decide.
        if playback.barge_in_claimed:
            return
        if len(frame.data) < 2:
            return

        rms = pcm16_rms(frame.data)

        with self._state_lock:
            if rms > self._BARGE_IN_RMS_THRESHOLD:
                self._barge_in_energy_count[session.id] = (
                    self._barge_in_energy_count.get(session.id, 0) + 1
                )
                # The run's sustained speech, what a duration-based strategy
                # measures (RFC §12.3.13, §12.6): the audio of its frames, not
                # the time they took to arrive. Frames held up by a stalled
                # loop come in a burst; their wait is no speech.
                run_us = self._barge_in_energy_audio_us.get(session.id, 0)
                self._barge_in_energy_audio_us[session.id] = run_us + _frame_us(frame)
            else:
                self._end_energy_run(session.id)

            triggered = (
                self._barge_in_energy_count.get(session.id, 0) >= self._BARGE_IN_FRAMES_REQUIRED
            )
            audio_us = self._barge_in_energy_audio_us.get(session.id, 0)
            binding_info = self._session_bindings.get(session.id)

        if not triggered:
            return
        if binding_info:
            room_id, _ = binding_info
            # Consult the interruption handler before firing barge-in
            # (respects InterruptionStrategy.DISABLED and other policies).
            # The energy run is itself the sustained-speech measurement, so
            # CONFIRMED gets a real duration here instead of a constant 0 —
            # and the counter is NOT reset while a strategy is still waiting
            # for the speech to sustain, or it could never reach its minimum.
            speech_duration_ms = audio_us // 1000
            # The words the STT heard in this burst decide under SEMANTIC; an
            # acknowledgement is not cut for running long (RFC §12.3.13). An
            # echo verdict past its grace is dropped first, its words with it.
            echo = self._echo_verdict(session.id)
            with self._state_lock:
                words = self._burst_words.get(session.id, "")
                acknowledged = bool(words) and self._burst_backchannel.get(session.id) == words
            if acknowledged or (echo is not None and echoes(words, echo)):
                # These words were judged already, an acknowledgement or the
                # echo of a response (one this playback may have cut short):
                # nothing new to decide.
                return
            if not words and self._waits_for_words(session.id, playback, speech_duration_ms):
                return
            decision = self._judge_barge_in(
                session.id,
                playback,
                speech_duration_ms=speech_duration_ms,
                speech_text=words,
                transcript_expected=True,
                speech_final=False,  # the latest partial: its last word may be cut
            )
            if decision.is_backchannel:
                self._report_burst_backchannel(session, words, room_id)
            if not decision.should_interrupt:
                return
            with self._state_lock:
                self._barge_in_energy_count[session.id] = 0
            logger.info(
                "Energy barge-in (post-denoiser): rms=%.0f, threshold=%.0f, pos=%dms",
                rms,
                self._BARGE_IN_RMS_THRESHOLD,
                playback.played_ms,
            )
            self._schedule(
                self._handle_barge_in(session, playback, room_id),
                name=f"energy_barge_in:{session.id}",
            )

    def _audible_reply(self, session_id: str) -> Any:
        """The reply the session hears now (under ``_state_lock``): playing,
        not draining, and past its first chunk when its stream is measured;
        None when there is none."""
        playback = self._playing_sessions.get(session_id)
        if playback is None:
            return None
        done_ev = self._playback_done_events.get(session_id)
        if done_ev is not None and done_ev.is_set():
            return None
        if playback.measured and playback.first_audio_at is None:
            return None
        return playback

    def _end_energy_run(self, session_id: str) -> None:
        """Forget the run of loud frames under way (under ``_state_lock``)."""
        self._barge_in_energy_count[session_id] = 0
        self._barge_in_energy_audio_us.pop(session_id, None)

    def _note_burst_words(self, session_id: str, text: str) -> None:
        """Keep the latest words of the utterance under way (continuous mode).

        They belong to the STT's utterance, not to a run of loud frames: the
        pauses between words end an energy run, never the utterance. They are
        forgotten at its final result and when the session is unbound.
        """
        with self._state_lock:
            self._burst_words[session_id] = text

    def _partials_verdicts(self, session_id: str) -> tuple[bool, bool]:
        """Whether the utterance's partials left their last words with no
        verdict, and whether they fired ON_BACKCHANNEL."""
        with self._state_lock:
            return session_id in self._burst_pending, session_id in self._burst_backchannel

    def _forget_burst_words(self, session_id: str) -> None:
        with self._state_lock:
            self._burst_words.pop(session_id, None)
            self._burst_backchannel.pop(session_id, None)
            self._burst_pending.pop(session_id, None)
            self._echo_bursts.pop(session_id, None)

    def _waits_for_words(
        self, session_id: str, playback: TTSPlaybackState, speech_duration_ms: int
    ) -> bool:
        """Whether an energy run without words yet waits for them before it may cut.

        While the echo guard is open, only words tell the response's echo from
        the person (RFC §12.3.13): the run waits for the STT's first partial,
        up to ``transcript_wait_ms``, as SEMANTIC does.
        """
        wait_ms = self._interruption_handler.config.transcript_wait_ms
        return speech_duration_ms < wait_ms and self._echo_guard_open(session_id, playback)

    def _echo_verdict(self, session_id: str, *, pop: bool = False) -> str | None:
        """The response whose echo the speech under way was taken for, while that holds.

        The verdict holds while its response plays and ``_ECHO_VERDICT_GRACE_S``
        after the session's playback ended; past that, it is dropped, so it
        never outlives its utterance (RFC §12.3.13), and the utterance's words,
        still the echo's when the STT never closed it, go with it: they would
        otherwise decide a barge-in on a later response.
        """
        with self._state_lock:
            playback = self._echo_bursts.get(session_id)
            if playback is None:
                return None
            playing = self._playing_sessions.get(session_id) is playback
            ended_at = self._last_tts_ended_at.get(session_id)
            holds = playing or (
                ended_at is not None and _clock.monotonic() - ended_at <= _ECHO_VERDICT_GRACE_S
            )
            if pop or not holds:
                del self._echo_bursts[session_id]
            words = self._burst_words.get(session_id, "")
            if not holds and words and echoes(words, playback.text):
                self._burst_words.pop(session_id, None)
                self._burst_backchannel.pop(session_id, None)
                self._burst_pending.pop(session_id, None)
        return playback.text if holds else None

    def _echoes_burst(self, session_id: str, text: str) -> bool:
        """Whether *text* still echoes the response the speech under way was taken for."""
        response = self._echo_verdict(session_id)
        return response is not None and echoes(text, response)

    def _took_for_echo(self, session_id: str, text: str) -> bool:
        """Whether a final is the echo of the response its first words were taken for.

        It may come once the response is over (an STT can take seconds to close
        a short utterance): the echo guard's verdict on its partials holds, as
        long as the final adds no word the response did not say (RFC §12.3.13).
        """
        response = self._echo_verdict(session_id, pop=True)
        return response is not None and echoes(text, response, cut_short=False)

    def _agents_own_voice(
        self,
        session_id: str,
        segments: list[SpeakerSegment],
        text: str,
        over: TTSPlaybackState | None,
    ) -> bool:
        """Whether a diarized final is the agent's own voice (RFC §12.3.13).

        A voice heard speaking while nothing played is a person's. One never
        heard so, whose words over a response are that response's, one
        misheard at most, is the response coming back past the echo canceller,
        which the STT took for another speaker: whatever ``echo_guard_ms``.
        """
        voices = {segment.speaker for segment in segments if segment.speaker}
        if len(voices) != 1:
            return False
        (voice,) = voices
        with self._state_lock:
            alone = self._voices_heard_alone.setdefault(session_id, set())
            if over is None:
                alone.add(voice)
                return False
            if voice in alone or not echoes_nearly(text, over.text):
                return False
        log_content(
            logger,
            logging.INFO,
            "Discarding the agent's own voice (%s over its response)",
            voice,
            content=text,
        )
        return True

    def _drop_echo_verdict(self, session_id: str) -> None:
        with self._state_lock:
            self._echo_bursts.pop(session_id, None)

    def _forget_voices_heard_alone(self, session_id: str) -> None:
        """A new stream numbers its voices afresh: a label heard alone on the
        last one names nobody on this one (RFC §12.3.13)."""
        with self._state_lock:
            self._voices_heard_alone.pop(session_id, None)

    def _final_cuts_in(
        self,
        session: VoiceSession,
        playback: TTSPlaybackState,
        text: str,
        room_id: str,
        *,
        acknowledged: bool,
    ) -> bool:
        """Judge a final over *playback* whose first words were taken for its
        echo, or left with no verdict, still being said.

        Nothing cut the response, as its partials echoed it; the final says
        words the response does not, so it is the person: judged now, as a
        whole utterance (past any minimum of sustained speech), and when the
        policy cuts, the playback is cut and the final is the turn (RFC
        §12.3.13). So is a final whose last partial was pending ("No" that
        might have been "noted"): no later words came to decide. A
        backchannel fires ON_BACKCHANNEL here unless its partials did
        (*acknowledged*): once per utterance, which is over, so nothing is
        kept for the next.
        """
        decision = self._judge_barge_in(
            session.id,
            playback,
            speech_duration_ms=self._interruption_handler.config.min_speech_ms,
            speech_text=text,
        )
        if decision.is_backchannel and not acknowledged:
            self._schedule(
                self._fire_backchannel_hook(session, text, room_id),
                name=f"backchannel:{session.id}",
                kit_work=True,
            )
        if not decision.should_interrupt:
            return False
        log_content(logger, logging.INFO, "Barge-in on a final judged whole", content=text)
        self._schedule(
            self._handle_barge_in(session, playback, room_id),
            name=f"barge_in:{session.id}",
        )
        return True

    def _report_burst_backchannel(self, session: VoiceSession, text: str, room_id: str) -> None:
        """Remember the words judged a backchannel; fire ON_BACKCHANNEL once per burst."""
        with self._state_lock:
            first = session.id not in self._burst_backchannel
            self._burst_backchannel[session.id] = text
        if not first:
            return
        self._schedule(
            self._fire_backchannel_hook(session, text, room_id),
            name=f"backchannel:{session.id}",
            kit_work=True,
        )

    def _on_processed_frame_for_stt(self, session: VoiceSession, frame: AudioFrame) -> None:
        """Feed every processed frame to the continuous STT stream.

        In continuous mode the STT provider handles endpointing
        server-side (e.g. Gradium ``end_text`` events), so we just
        buffer and forward audio without any local silence detection.

        Also performs energy-based barge-in on post-denoiser audio
        during TTS playback via :meth:`_check_energy_barge_in`.
        """
        from .voice import _STT_STREAM_BUFFER_BYTES

        # Energy barge-in on post-denoiser audio during TTS playback
        with self._state_lock:
            playback = self._playing_sessions.get(session.id)
        if playback:
            # Skip energy barge-in during drain period (send_audio returned,
            # waiting for echo decay) — nothing is actually playing.
            done_ev = self._playback_done_events.get(session.id)
            if done_ev is None or not done_ev.is_set():
                self._check_energy_barge_in(session, frame, playback)
        elif self._barge_in_energy_count.get(session.id, 0) > 0:
            with self._state_lock:
                self._end_energy_run(session.id)

        stream_state = self._stt_streams.get(session.id)
        if stream_state is None or stream_state.cancelled:
            return

        stream_state.frame_buffer.extend(frame.data)
        stream_state.frame_buffer_rate = frame.sample_rate
        if len(stream_state.frame_buffer) >= _STT_STREAM_BUFFER_BYTES:
            self._flush_stt_buffer(stream_state, session.id)

    async def _kept_stream_audio(
        self, state: _STTStreamState, queue: asyncio.Queue[Any], first_chunk: AudioChunk
    ) -> AsyncIterator[AudioChunk]:
        """The audio of a kept stream, never behind the clock.

        A provider closes a stream whose audio falls behind real time (Meta
        Muse: 1008 ~15 s after the audio stops, measured 2026-09-27), which
        would start a new label epoch. A muted microphone during playback
        sends nothing, and lost packets leave a stream short without any
        pause, over a whole call. So whenever the queue stays empty for a
        pacing period, the time the stream is behind is filled: the audio
        buffered so far, then silence. Only a pause is filled, never the
        middle of speech. The stream ends on the queue's sentinel or when the
        session's STT is cancelled. The stream is kept level with the media
        clock (``roomkit._clock``), the real one unless a test installs another.
        """
        from .voice import _KEPT_STREAM_PACE_S

        opened = _clock.monotonic()
        sent = _duration(first_chunk)
        yield first_chunk
        while not state.cancelled:
            try:
                chunk = await _clock.wait_for(queue.get(), _KEPT_STREAM_PACE_S)
            except TimeoutError:
                behind = _clock.monotonic() - opened - sent
                if behind >= _KEPT_STREAM_PACE_S:
                    for pad in self._padding(state, behind):
                        sent += _duration(pad)
                        yield pad
                continue
            if chunk is None:
                return
            sent += _duration(chunk)
            yield chunk

    def _padding(self, state: _STTStreamState, seconds: float) -> list[AudioChunk]:
        """``seconds`` of audio: what is buffered, then silence for the rest."""
        rate = state.frame_buffer_rate
        buffered = bytes(state.frame_buffer)
        state.frame_buffer.clear()
        silence = b"\x00" * max(int(rate * seconds) * 2 - len(buffered), 0)
        return [AudioChunk(data=data, sample_rate=rate) for data in (buffered, silence) if data]

    def _start_continuous_stt(self, session: VoiceSession) -> None:
        """Start continuous STT streaming for a session.

        Opens a long-lived stream to the STT provider and relies on the
        provider's server-side VAD / endpointing (e.g. Gradium ``end_text``
        events).  Individual segments are accumulated; when the provider
        yields ``is_final=True`` the accumulated text is treated as a
        complete utterance and routed to the AI.

        The stream auto-restarts on provider errors or session-duration
        limits (Gradium allows up to 300 s per stream).
        """
        from .voice import _STTStreamState

        with self._state_lock:
            binding_info = self._session_bindings.get(session.id)
        if not binding_info or not self._stt:
            return
        room_id, _ = binding_info
        logger.info("Starting continuous STT for session %s", session.id)

        queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=500)
        state = _STTStreamState(queue=queue)
        self._stt_streams[session.id] = state

        # A diarizing STT's labels hold within one stream, so its stream is kept
        # across turns and through silence (RFC §12.2.3), as is the stream of a
        # provider that cuts its own turns in it (RFC §12.2); other providers
        # get a fresh stream per turn.
        diarizing = diarizes(self._stt)
        keep_stream = keeps_stream(self._stt)

        async def run_continuous(state: _STTStreamState) -> None:
            backoff = 0.1
            while not state.cancelled:
                # Fresh queue + WebSocket per turn (avoids server-side overlap),
                # or per cycle of a kept stream (an error, a language change).
                # Keep frame_buffer intact — audio arriving during the
                # reconnection gap (sleep + WebSocket connect) is preserved
                # and will be flushed to the new queue on the next frame.
                old_queue = state.queue
                state.queue = asyncio.Queue[Any](maxsize=500)
                dropped = _carry_over(old_queue, state.queue)
                if dropped:
                    logger.warning(
                        "STT reconnect for %s: dropped %.1fs of buffered audio, "
                        "kept the last %.0fs",
                        session.id,
                        dropped,
                        _CARRY_OVER_MAX_S,
                    )
                cur_queue = state.queue

                async def audio_gen(
                    first_chunk: AudioChunk,
                    q: asyncio.Queue[Any] = cur_queue,
                ) -> AsyncIterator[AudioChunk]:
                    from .voice import _STT_INACTIVITY_TIMEOUT_S

                    # Yield the pre-fetched first chunk immediately so the
                    # STT provider gets audio right after connecting.
                    yield first_chunk
                    while True:
                        try:
                            chunk = await asyncio.wait_for(
                                q.get(), timeout=_STT_INACTIVITY_TIMEOUT_S
                            )
                        except TimeoutError:
                            # No audio for timeout period — flush remaining
                            # buffer and close the stream so the provider
                            # can yield accumulated text as final.
                            if state.frame_buffer:
                                from roomkit.voice.base import AudioChunk as OutChunk

                                yield OutChunk(
                                    data=bytes(state.frame_buffer),
                                    sample_rate=state.frame_buffer_rate,
                                )
                                state.frame_buffer.clear()
                            logger.info(
                                "Audio inactivity timeout (%.1fs) for %s, closing STT stream",
                                _STT_INACTIVITY_TIMEOUT_S,
                                session.id,
                            )
                            return
                        if chunk is None:
                            return
                        yield chunk

                try:
                    if self._stt is None:
                        raise RuntimeError("STT provider not configured")
                    barge_in_fired = False
                    backoff = 0.1

                    # Wait for the first audio chunk before connecting the
                    # STT stream.  This avoids opening a WebSocket that sits
                    # idle — some providers lose the first audio after a
                    # long idle period.
                    first_chunk = await cur_queue.get()
                    if first_chunk is None or state.cancelled:
                        continue

                    last_tts = self._last_tts_ended_at.get(session.id, 0.0)
                    since_tts = _clock.monotonic() - last_tts if last_tts else -1.0
                    logger.info(
                        "Continuous STT stream cycle starting for %s (since_tts=%.1fs)",
                        session.id,
                        since_tts,
                    )
                    epoch = state.streams_opened
                    state.streams_opened += 1
                    self._forget_voices_heard_alone(session.id)
                    barge_in_playback: Any = None
                    # The playback the utterance under way began over, if any.
                    began_over: Any = None
                    stream_audio = (
                        self._kept_stream_audio(state, cur_queue, first_chunk)
                        if keep_stream
                        else audio_gen(first_chunk)
                    )
                    utterance = (
                        Utterance()
                        if getattr(self._stt, "supports_speech_end", False) is True
                        else None
                    )
                    async for result in self._stt.transcribe_stream(
                        stream_audio, **self._stt_call_kwargs(session.id)
                    ):
                        if utterance is not None:
                            result = utterance.receive(result)
                        if state.cancelled:
                            break
                        with self._state_lock:
                            playing = session.id in self._playing_sessions
                            current_playback = self._playing_sessions.get(session.id)
                        if keep_stream and current_playback is not barge_in_playback:
                            # A kept stream never starts over: a barge-in holds
                            # only for the playback it cut, even when no final
                            # with words followed it (a cough).
                            barge_in_fired = False

                        # Provider signals speech detected (server-side VAD)
                        if result.is_speech_start:
                            began_over = current_playback
                            if not playing:
                                # Speech that starts once nothing plays is no
                                # echo: an earlier verdict says nothing of it.
                                self._drop_echo_verdict(session.id)
                            self._schedule(
                                self._fire_speech_start_hooks(session, room_id),
                                name=f"speech_start:{session.id}",
                                kit_work=True,
                            )

                        if result.is_final and result.text:
                            held_back_by = self._echo_verdict(session.id, pop=True)
                            echo_of_response = held_back_by is not None and echoes(
                                result.text, held_back_by, cut_short=False
                            )
                            # Words the partials left undecided, or that
                            # were not the echo after all: the final decides.
                            pending, acknowledged = self._partials_verdicts(session.id)
                            judge_final = pending or (
                                held_back_by is not None and not echo_of_response
                            )
                            # The utterance is over: its words and verdict
                            # say nothing about the next one.
                            self._forget_burst_words(session.id)
                            last_tts = self._last_tts_ended_at.get(session.id, 0.0)
                            since_tts_now = _clock.monotonic() - last_tts if last_tts else -1.0
                            log_content(
                                logger,
                                logging.INFO,
                                "STT final (playing=%s, barge_in=%s, since_tts=%.1fs)",
                                playing,
                                barge_in_fired,
                                since_tts_now,
                                content=result.text,
                            )
                            # During playback (and no barge-in), this is
                            # almost certainly TTS echo leaking through AEC.
                            # Discard it and reconnect for a fresh stream.
                            with self._state_lock:
                                playback = self._playing_sessions.get(session.id)
                            if (
                                not barge_in_fired
                                and playback is not None
                                and judge_final
                                and self._final_cuts_in(
                                    session,
                                    playback,
                                    result.text,
                                    room_id,
                                    acknowledged=acknowledged,
                                )
                            ):
                                barge_in_fired = True
                                barge_in_playback = playback
                            if not barge_in_fired and (playback or echo_of_response):
                                log_content(
                                    logger,
                                    logging.INFO,
                                    "Discarding echo transcription %s",
                                    "during playback" if playback else "of the response",
                                    content=result.text,
                                )
                                if keep_stream:
                                    continue  # the stream, and its labels, stay
                                with contextlib.suppress(asyncio.QueueFull):
                                    cur_queue.put_nowait(None)
                                break

                            # The words that cut the playback: the person's
                            # turn, whatever playback the cut has not yet
                            # removed when this final is handled (RFC §12.3.13).
                            cut_by_it = barge_in_fired
                            barge_in_fired = False
                            if not keep_stream:
                                # Signal audio gen to stop so the SDK's
                                # sender task unblocks and the stream
                                # closes cleanly (no timeout needed).
                                with contextlib.suppress(asyncio.QueueFull):
                                    cur_queue.put_nowait(None)
                            # The lock sees the final before the next cycle
                            # opens, so a new language lands on that cycle. A
                            # kept stream is ended for it (a language holds
                            # for the life of a stream).
                            self._observe_stt_language(session, result, restart=keep_stream)
                            # The pipeline stage's speaker, taken as the final
                            # lands; an STT label outranks it.
                            stage_speaker = (
                                None if diarizing else self._pipeline_speaker(session.id)
                            )
                            segments = _segments_of(result) if diarizing else None
                            over = began_over or (barge_in_playback if cut_by_it else None)
                            began_over = None
                            if segments is not None and self._agents_own_voice(
                                session.id, segments, result.text, over
                            ):
                                continue  # the stream, and its labels, stay
                            # Provider signals turn complete — route to AI
                            self._schedule(
                                self._handle_continuous_transcription(
                                    session,
                                    result.text,
                                    room_id,
                                    language=result.language,
                                    segments=segments,
                                    epoch=epoch,
                                    speaker=stage_speaker,
                                    cut_playback=cut_by_it,
                                    in_order=keep_stream,
                                ),
                                name=f"continuous_stt:{session.id}",
                                turn=True,
                            )
                        elif not result.is_final and result.text:
                            # Barge-in: user speaking during TTS playback
                            if not barge_in_fired:
                                with self._state_lock:
                                    playback = self._playing_sessions.get(session.id)
                                # Skip barge-in during drain period (send_audio
                                # returned, waiting for echo decay).
                                drain_ev = self._playback_done_events.get(session.id)
                                draining = drain_ev is not None and drain_ev.is_set()
                                # Words taken for a response's echo decide no
                                # barge-in on any response, as on the energy
                                # path (RFC §12.3.13).
                                if (
                                    playback
                                    and not draining
                                    and not self._echoes_burst(session.id, result.text)
                                ):
                                    # The partial is what SEMANTIC classifies —
                                    # a detector given "" cannot tell "uh-huh"
                                    # from "wait, stop".
                                    self._note_burst_words(session.id, result.text)
                                    decision = self._judge_barge_in(
                                        session.id,
                                        playback,
                                        speech_text=result.text,
                                        speech_final=False,
                                    )
                                    if decision.is_backchannel:
                                        self._report_burst_backchannel(
                                            session, result.text, room_id
                                        )
                                    log_content(
                                        logger,
                                        logging.INFO,
                                        "Barge-in eval on a partial (pos=%dms interrupt=%s)",
                                        playback.played_ms,
                                        decision.should_interrupt,
                                        content=result.text,
                                    )
                                    if decision.should_interrupt:
                                        barge_in_fired = True
                                        barge_in_playback = playback
                                        self._schedule(
                                            self._handle_barge_in(session, playback, room_id),
                                            name=f"barge_in:{session.id}",
                                        )
                            # An echo is nobody's words: its partials are not
                            # published, as its final is no turn (§12.3.13).
                            if not self._echoes_burst(session.id, result.text):
                                await self._fire_partial_transcription_hook(
                                    session, result, room_id
                                )
                except asyncio.CancelledError:
                    return
                except Exception:
                    logger.exception(
                        "Continuous STT stream error for session %s",
                        session.id,
                    )
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2, 30.0)

                if not state.cancelled:
                    # A stream's end ends its utterance: no final of it comes.
                    self._forget_burst_words(session.id)
                    last_tts = self._last_tts_ended_at.get(session.id, 0.0)
                    since_tts_end = _clock.monotonic() - last_tts if last_tts else -1.0
                    logger.info(
                        "STT stream cycle ended for %s, reconnecting (since_tts=%.1fs)",
                        session.id,
                        since_tts_end,
                    )
                    await asyncio.sleep(0.1)

        try:
            loop = asyncio.get_running_loop()
            state.task = loop.create_task(
                run_continuous(state), name=f"continuous_stt:{session.id}"
            )
            state.task.add_done_callback(self._task_done)
            self._scheduled_tasks.add(state.task)
        except RuntimeError:
            self._stt_streams.pop(session.id, None)

    def _stop_continuous_stt(self, session_id: str) -> None:
        """Stop continuous STT for a session."""
        self._cancel_stt_stream(session_id)

    def _record_user_turn(
        self,
        session: VoiceSession,
        transcript: str,
        final_text: str,
        *,
        audio: bytes | None = None,
        sample_rate: int = 16000,
        dtmf_seen: bool = False,
    ) -> None:
        """Add the utterance to the session's TTS context (RFC §12.2.2).

        Runs after ON_TRANSCRIPTION, with the text as the hooks left it; a
        changed text means a redaction, and the audio is then not kept.
        """
        if self._tts_context is None or not final_text.strip():
            return
        self._tts_context.add_user_turn(
            session.id,
            session.participant_id,
            final_text,
            audio=audio,
            sample_rate=sample_rate,
            text_changed=final_text != transcript,
            dtmf_seen=dtmf_seen,
        )

    async def _handle_continuous_transcription(
        self,
        session: VoiceSession,
        text: str,
        room_id: str,
        *,
        language: str | None = None,
        segments: list[SpeakerSegment] | None = None,
        epoch: int = 0,
        speaker: SpeakerAttribution | None = None,
        cut_playback: bool = False,
        in_order: bool = False,
    ) -> None:
        """Process a transcription result from continuous STT.

        ``segments`` is set for a diarizing STT: each segment is then its own
        transcript, with its speaker, in its own room message (RFC §12.2.3);
        ``epoch`` numbers the stream the labels come from. ``cut_playback``: the
        words of this final cut the playback, so they are the person's even while
        the cut, a task of its own, has not removed the playback yet.

        A kept stream's finals (``in_order``) go through one at a time, in the
        order they were scheduled: the stream can deliver the next turn's
        final while the previous one is still in its hooks, and the room must
        see them in the order they were said. The lock covers the hooks and
        the commit of each message, never the reply to it.
        """
        if not self._framework or not text.strip():
            return
        if not in_order:
            await self._process_continuous_final(
                session,
                text,
                room_id,
                language=language,
                segments=segments,
                epoch=epoch,
                speaker=speaker,
                cut_playback=cut_playback,
            )
            return
        lock = self._transcript_locks.setdefault(session.id, asyncio.Lock())
        async with lock:
            await self._process_continuous_final(
                session,
                text,
                room_id,
                language=language,
                segments=segments,
                epoch=epoch,
                speaker=speaker,
                cut_playback=cut_playback,
                ordered=True,
            )

    async def _process_continuous_final(
        self,
        session: VoiceSession,
        text: str,
        room_id: str,
        *,
        language: str | None,
        segments: list[SpeakerSegment] | None,
        epoch: int,
        speaker: SpeakerAttribution | None = None,
        cut_playback: bool = False,
        ordered: bool = False,
    ) -> None:
        """One continuous-mode final, from the echo check to the room.

        ``speaker`` is the pipeline stage's, for a final the STT labelled not. A
        final that cut the playback (``cut_playback``) is never taken for echo.
        ``ordered``: the caller holds the session's transcript lock, so the
        message is committed under it and its delivery awaited outside it.
        """
        if not self._framework:
            return
        _vs_token = None
        try:
            from roomkit.telemetry.context import reset_span, set_current_span

            _vs_parent = getattr(self, "_voice_session_spans", {}).get(session.id)
            _vs_token = (
                set_current_span(_vs_parent, telemetry=getattr(self, "_telemetry", None))
                if _vs_parent
                else None
            )

            with self._state_lock:
                playback = self._playing_sessions.get(session.id)
            last_tts_end = self._last_tts_ended_at.get(session.id, 0.0)
            since_tts = _clock.monotonic() - last_tts_end if last_tts_end else -1.0

            if playback and not cut_playback:
                log_content(
                    logger,
                    logging.WARNING,
                    "Discarding echo during playback (pos=%dms)",
                    playback.played_ms,
                    content=text,
                )
                return

            log_content(
                logger,
                logging.INFO,
                "Transcription (since_tts_end=%.1fs)",
                since_tts,
                content=text,
            )

            backend = self._resolve_session_backend(session)
            if backend:
                await backend.send_transcription(session, text, "user")
            # Broadcast to other bridged participants
            await self._broadcast_bridge_transcription(session, text, room_id)

            hooks = RoomHooks(self._framework, room_id)
            # Fire ON_SPEECH_END hooks (continuous mode synthesises speech events)
            await self._announce_speech_end(session, hooks)

            if segments is None:
                await self._deliver_transcript(
                    session, text, room_id, hooks, language, speaker, ordered=ordered
                )
                return
            for segment in segments:
                labelled = SpeakerAttribution.of(segment.speaker, epoch)
                await self._deliver_transcript(
                    session, segment.text, room_id, hooks, language, labelled, ordered=True
                )

        except Exception as exc:
            logger.exception("Error processing continuous STT transcription")
            # Emit stt_error like the VAD twin (_process_speech_end), so event
            # consumers see a continuous-mode routing failure too.
            if self._framework:
                try:
                    await self._framework._emit_framework_event(
                        "stt_error",
                        room_id=room_id,
                        data={
                            "session_id": session.id,
                            "provider": self._stt.name if self._stt else "unknown",
                            "error": str(exc),
                        },
                    )
                except Exception:
                    logger.exception("Error emitting stt_error")
        finally:
            if _vs_token is not None:
                reset_span(_vs_token)

    async def _deliver_transcript(
        self,
        session: VoiceSession,
        text: str,
        room_id: str,
        hooks: RoomHooks,
        language: str | None,
        speaker: SpeakerAttribution | None,
        *,
        ordered: bool = False,
        passage: AudioFrame | None = None,
        dtmf_seen: bool = False,
        first_in_passage: bool = False,
        binding: PassageBinding | None = None,
    ) -> bool:
        """ON_TRANSCRIPTION, the TTS context, then the turn detector or the room.

        ``speaker`` is who said ``text``, from a diarizing STT or the pipeline's
        diarization stage: the hook sees the label, its epoch and the name, and
        may rename the speaker (RFC §12.2.3). An STT label that changes speaker
        fires ON_SPEAKER_CHANGE; the pipeline stage fires its own. ``ordered``
        is set under a kept stream's ordering lock: the reply is then awaited
        outside it.
        """
        if not self._framework or not text.strip():
            return False
        tx_event = _transcription_event(session, text, language, speaker)
        transcription_result = await hooks.run_sync(HookTrigger.ON_TRANSCRIPTION, tx_event)
        if not transcription_result.allowed:
            logger.info("Transcription blocked by hook: %s", transcription_result.reason)
            return False

        if binding is not None:
            if self._passage_sessions.get(session.id) is not binding:
                return False
            if first_in_passage and not await self._supersede_unheard_turn(session):
                self._release_unheard_turn(session.id)
        final_text = _extract_transcription_text(transcription_result.event, text)
        speaker = _with_hook_attribution(speaker, transcription_result.event)
        if speaker is not None and speaker.source == "stt":
            self._note_stt_speaker(session, speaker, room_id)
        self._record_user_turn(
            session,
            text,
            final_text,
            audio=passage.data if passage else None,
            sample_rate=passage.sample_rate if passage else 16000,
            dtmf_seen=dtmf_seen,
        )

        await_delivery = not ordered
        turn_detector = self._pipeline_config.turn_detector if self._pipeline_config else None
        if turn_detector is not None:
            await self._evaluate_turn(
                session,
                final_text,
                room_id,
                hooks,
                audio_bytes=passage.data if passage else None,
                speaker=speaker,
                await_delivery=await_delivery,
            )
        else:
            await self._route_text(
                session, final_text, room_id, speaker=speaker, await_delivery=await_delivery
            )
        return True

    async def _announce_speech_end(self, session: VoiceSession, hooks: RoomHooks) -> None:
        """Run ON_SPEECH_END's observers, whose failure never costs the utterance.

        An ASYNC hook cannot block (RFC §9.3): a context that does not read
        (the room gone from the store, the store failing) skips the observers
        and the utterance goes on to the STT and the room, as it does when no
        hook is registered.
        """
        try:
            await self._run_ordered_voice_hook(
                session.id, hooks, HookTrigger.ON_SPEECH_END, session
            )
        except Exception:
            logger.warning("ON_SPEECH_END hooks skipped for session %s", session.id, exc_info=True)

    def _pipeline_speaker(self, session_id: str) -> SpeakerAttribution | None:
        """The pipeline stage's speaker for the transcript at hand, when asked for."""
        tally = self._pipeline_speaker_tally
        return tally.take(session_id) if tally is not None else None

    def _note_stt_speaker(
        self, session: VoiceSession, speaker: SpeakerAttribution, room_id: str
    ) -> None:
        """Fire ON_SPEAKER_CHANGE (source ``stt``) when this segment changes speaker."""
        tracker = self._speaker_trackers.setdefault(session.id, SpeakerTracker())
        is_new = tracker.observe(speaker.label, speaker.epoch)
        if is_new is None or speaker.label is None:
            return
        event = SpeakerChangeEvent(
            session=session,
            speaker_id=speaker.label,
            confidence=None,
            is_new_speaker=is_new,
            source="stt",
            speaker_epoch=speaker.epoch,
        )
        self._schedule(
            self._fire_speaker_change_event(session, event, room_id),
            name=f"speaker_change:{session.id}",
            kit_work=True,
        )

    # -----------------------------------------------------------------
    # Speech-end processing (VAD mode)
    # -----------------------------------------------------------------

    async def _previews_ended(self, state: _STTStreamState | None) -> _STTStreamState | None:
        """Wait for an adapted stream to stop, then let the segment be recognized.

        Its previews stopped with the speech (:meth:`_end_stt_stream`); a
        preview decode under way ends first. None is returned so the caller
        makes the complete recognition of the VAD segment that confirms the
        turn (RFC §12.2), unless it was made already.
        """
        if state is None or not state.previews_only or state.confirmed:
            return state
        if state.task is not None:
            await asyncio.wait({state.task})
        return None

    async def _recognize_utterance(
        self,
        session: VoiceSession,
        audio: bytes,
        room_id: str,
        sample_rate: int,
        *,
        mode: str = "batch",
    ) -> TranscriptionResult:
        """One complete recognition of a VAD segment, timed and traced as *mode*:
        ``"adapted"`` when it confirms an adapted stream's previews."""
        stt = self._stt
        if stt is None:
            raise RuntimeError("STT provider not configured")
        audio_frame = AudioFrame(data=audio, sample_rate=sample_rate, channels=1, sample_width=2)
        _t = getattr(self._framework, "_telemetry", None)
        telemetry = _t if isinstance(_t, TelemetryProvider) else _NOOP
        t0 = time.monotonic()
        parent = getattr(self, "_voice_session_spans", {}).get(session.id)
        span_id = telemetry.start_span(
            SpanKind.STT_TRANSCRIBE,
            f"stt.{mode}",
            parent_id=parent,
            room_id=room_id,
            session_id=session.id,
            channel_id=self.channel_id,
            attributes={Attr.PROVIDER: stt.name, Attr.STT_MODE: mode},
        )
        try:
            result = await stt.transcribe(audio_frame, **self._stt_call_kwargs(session.id))
        except Exception:
            telemetry.end_span(span_id, status="error", error_message="batch STT failed")
            raise
        ttfb_ms = (time.monotonic() - t0) * 1000
        telemetry.end_span(
            span_id,
            attributes={
                Attr.STT_TEXT_LENGTH: len(result.text) if result.text else 0,
                Attr.TTFB_MS: round(ttfb_ms, 1),
                Attr.DURATION_MS: round(ttfb_ms, 1),
            },
        )
        attributes = {Attr.PROVIDER: stt.name}
        if mode != "batch":
            attributes[Attr.STT_MODE] = mode
        telemetry.record_metric(
            "roomkit.stt.duration_ms", ttfb_ms, unit="ms", attributes=attributes
        )
        return result

    async def _confirm_held_speech(
        self, session: VoiceSession, audio: bytes, room_id: str, state: _STTStreamState
    ) -> _STTStreamState:
        """Recognize a held segment of an adapted stream once, to judge its words.

        The returned state carries that recognition as its final, so the turn
        it may become is not recognized a second time. A failed recognition
        is reported and leaves no words.
        """
        await self._previews_ended(state)
        # Only the recognition speaks for the segment, not its previews.
        confirmed = dataclasses.replace(
            state,
            task=None,
            cancelled=False,
            error=False,
            partial_text=None,
            partial_result=None,
            final_text=None,
            final_result=None,
            confirmed=True,
        )
        try:
            result = await self._recognize_utterance(
                session, audio, room_id, self._pipeline_audio_rate(session), mode="adapted"
            )
        except Exception as exc:
            logger.exception("Error confirming held speech")
            await self._report_stt_error(session, room_id, exc)
            return confirmed
        confirmed.final_text, confirmed.final_result = result.text, result
        return confirmed

    async def _report_stt_error(
        self, session: VoiceSession, room_id: str, error: Exception
    ) -> None:
        if not self._framework:
            return
        try:
            await self._framework._emit_framework_event(
                "stt_error",
                room_id=room_id,
                data={
                    "session_id": session.id,
                    "provider": self._stt.name if self._stt else "unknown",
                    "error": str(error),
                },
            )
        except Exception:
            logger.exception("Error emitting stt_error")

    async def _judge_held_speech(
        self,
        session: VoiceSession,
        audio: bytes,
        room_id: str,
        stream_state: _STTStreamState,
        *,
        speech_duration_ms: int,
        speaker_claim: Future[SpeakerAttribution | None] | None = None,
        dtmf_seen: bool = False,
        transcript: DueTranscript | None = None,
    ) -> None:
        """Process a held segment that ended before its first word, if its final words are a turn.

        SEMANTIC held it during playback for words that a streaming STT often
        releases only at the end (RFC §12.3.13). No words, or a backchannel,
        is discarded while the bot talks on; anything else cuts the bot off if
        it still speaks and becomes the user's turn.
        """
        transcript = transcript or self._expect_transcript(session.id)
        try:
            if stream_state.previews_only:
                stream_state = await self._confirm_held_speech(
                    session, audio, room_id, stream_state
                )
            elif stream_state.task is not None:
                await _await_stream_end(stream_state.task, session.id)
            words = stream_state.final_text or stream_state.partial_text or ""
            final = bool(stream_state.final_text)
            if not await self._held_words_are_a_turn(
                session, room_id, words, speech_duration_ms, final=final
            ):
                logger.debug("Held speech of %s ended without a turn in it: discarded", session.id)
                self._release_unheard_turn(session.id)
                return
            log_content(
                logger,
                logging.INFO,
                "Held speech judged on its final words (session %s)",
                session.id,
                content=words,
            )
            with self._state_lock:
                playback = self._playing_sessions.get(session.id)
            await self._fire_speech_start_hooks(session, room_id)
            if playback is not None:
                await self._handle_barge_in(session, playback, room_id)
            await self._process_speech_end(
                session,
                audio,
                room_id,
                stream_state,
                dtmf_seen=dtmf_seen,
                speaker_claim=speaker_claim,
                transcript=transcript,
            )
        finally:
            transcript.settle()

    async def _held_words_are_a_turn(
        self,
        session: VoiceSession,
        room_id: str,
        words: str,
        speech_duration_ms: int,
        *,
        final: bool,
    ) -> bool:
        """Whether a held segment's last *words* are the user's turn, a backchannel reported.

        *final* says they are the STT's final, compared in whole words; a
        partial's last word may be cut (RFC §12.3.13)."""
        if not words:
            return False
        with self._state_lock:
            playback = self._playing_sessions.get(session.id)
        if playback is None:
            # The bot finished meanwhile: plain speech is a turn, its echo not.
            return not self._took_for_echo(session.id, words)
        decision = self._judge_barge_in(
            session.id,
            playback,
            speech_duration_ms=speech_duration_ms,
            speech_text=words,
            speech_final=final,
        )
        if decision.is_backchannel:
            await self._fire_backchannel_hook(session, words, room_id)
        return bool(decision.should_interrupt)

    async def _transcribe_diarized_passage(
        self, scoped: PassageBinding, audio: bytes, room_id: str, hooks: RoomHooks, dtmf_seen: bool
    ) -> bool:
        """Decode and commit every segment in the binding's capture order."""

        session = scoped.session
        lock = self._transcript_locks.setdefault(session.id, asyncio.Lock())
        async with lock:
            if self._passage_sessions.get(session.id) is not scoped:
                return False
            await self._announce_speech_end(session, hooks)
            frame = AudioFrame(data=audio, sample_rate=self._pipeline_audio_rate(session))
            result = await scoped.recognizer.transcribe(frame, **self._stt_call_kwargs(session.id))
            if self._passage_sessions.get(session.id) is not scoped:
                return False
            self._observe_stt_language(session, result)
            if not result.text.strip():
                return False
            backend = self._resolve_session_backend(session)
            if backend:
                await backend.send_transcription(session, result.text, "user")
            await self._broadcast_bridge_transcription(session, result.text, room_id)
            segments = _segments_of(result)
            accepted = False
            for segment in segments:
                if self._passage_sessions.get(session.id) is not scoped:
                    return False
                routed = await self._deliver_transcript(
                    session,
                    segment.text,
                    room_id,
                    hooks,
                    result.language,
                    SpeakerAttribution.of(segment.speaker, 0),
                    ordered=True,
                    first_in_passage=not accepted,
                    binding=scoped,
                    passage=frame if len(segments) == 1 else None,
                    dtmf_seen=dtmf_seen,
                )
                accepted |= routed
            return accepted

    def _process_speech_end(
        self,
        session: VoiceSession,
        audio: bytes,
        room_id: str,
        stream_state: _STTStreamState | None = None,
        *,
        dtmf_seen: bool = False,
        speaker_claim: Future[SpeakerAttribution | None] | None = None,
        transcript: DueTranscript | None = None,
    ) -> Coroutine[Any, Any, None]:
        # Capture the binding before scheduling. The transport can reuse even
        # the same VoiceSession object while a prior hook or decoder is waiting.
        scope = self._passage_sessions.get(session.id)
        return self._finish_speech_end(
            session,
            audio,
            room_id,
            stream_state,
            dtmf_seen=dtmf_seen,
            speaker_claim=speaker_claim,
            transcript=transcript,
            scope=scope,
        )

    async def _finish_speech_end(
        self,
        session: VoiceSession,
        audio: bytes,
        room_id: str,
        stream_state: _STTStreamState | None = None,
        *,
        dtmf_seen: bool = False,
        speaker_claim: Future[SpeakerAttribution | None] | None = None,
        transcript: DueTranscript | None = None,
        scope: PassageBinding | None,
    ) -> None:
        """Process speech end: fire hooks, transcribe, route inbound.

        ON_SPEECH_END hooks are fired here (not in _on_pipeline_vad_event)
        to guarantee ordering: ON_SPEECH_END always fires before
        ON_TRANSCRIPTION and before routing to the AI.

        Args:
            stream_state: The STT stream state popped by the caller
                (_on_pipeline_speech_end) so it is immune to a rapid
                SPEECH_START overwriting _stt_streams[session.id].
            speaker_claim: With ``pipeline_speakers``, the utterance's
                speaker as the diarization stage will have heard it.
            transcript: The segment's transcript as the turn waits for it,
                expected when the speech ended; settled here at the latest.
        """
        if self._segmented_diarization and (
            scope is None
            or scope.session is not session
            or self._passage_sessions.get(session.id) is not scope
        ):
            return
        transcript = transcript or self._expect_transcript(session.id)
        if not self._framework:
            transcript.settle()
            return

        task = asyncio.current_task()
        if scope is not None and task is not None:
            scope.tasks.add(task)

        from roomkit.telemetry.context import reset_span, set_current_span

        _vs_parent = getattr(self, "_voice_session_spans", {}).get(session.id)
        _vs_token = (
            set_current_span(_vs_parent, telemetry=getattr(self, "_telemetry", None))
            if _vs_parent
            else None
        )
        # Whether this segment settled the response it held (RFC §12.3.12).
        settled = False
        try:
            hooks = RoomHooks(self._framework, room_id)
            if scope is not None:
                settled = await self._transcribe_diarized_passage(
                    scope, audio, room_id, hooks, dtmf_seen
                )
                return
            await self._announce_speech_end(session, hooks)

            # Transcribe if STT is configured
            if not self._stt:
                logger.warning("Speech ended but no STT provider configured")
                return

            # The segment left the pipeline after its inbound resampler.
            sample_rate = self._pipeline_audio_rate(session)

            # Try to collect streaming STT result; fall back to batch
            text: str | None = None
            result: TranscriptionResult | None = None
            adapted = stream_state is not None and stream_state.previews_only
            stream_state = await self._previews_ended(stream_state)
            if stream_state is not None and not stream_state.error and not stream_state.cancelled:
                try:
                    if stream_state.task is not None:
                        await _await_stream_end(stream_state.task, session.id)
                    if stream_state.final_text is not None:
                        text, result = stream_state.final_text, stream_state.final_result
                    else:
                        text, result = stream_state.partial_text, stream_state.partial_result
                    if text:
                        logger.debug("STT stream result for %s: %s", session.id, redact(text))
                    elif text is None:
                        logger.debug(
                            "STT stream returned no text for %s, falling back to batch",
                            session.id,
                        )
                except Exception:
                    logger.exception("STT stream collection error for %s", session.id)
            elif stream_state is not None:
                logger.debug(
                    "STT stream unusable for %s (error=%s, cancelled=%s)",
                    session.id,
                    stream_state.error,
                    stream_state.cancelled,
                )

            # Batch fallback: no stream, stream error, or no final text
            if text is None:
                if stream_state is not None:
                    reason = "stream returned no text"
                    if stream_state.error:
                        reason = f"stream error: {stream_state.error}"
                    elif stream_state.cancelled:
                        reason = "stream was cancelled"
                    logger.info(
                        "STT stream→batch fallback for %s (%s) — "
                        "sending %d bytes to batch transcribe",
                        session.id,
                        reason,
                        len(audio),
                    )
                result = await self._recognize_utterance(
                    session, audio, room_id, sample_rate, mode="adapted" if adapted else "batch"
                )
                text = result.text

            if text is None:
                return

            elif stream_state is not None and not stream_state.confirmed:
                # Record streaming STT metrics
                _t = getattr(self._framework, "_telemetry", None)
                telemetry = _t if isinstance(_t, TelemetryProvider) else _NOOP
                telemetry.record_metric(
                    "roomkit.stt.duration_ms",
                    0,
                    unit="ms",
                    attributes={
                        Attr.PROVIDER: self._stt.name,
                        Attr.STT_MODE: "stream",
                        Attr.STT_TEXT_LENGTH: len(text),
                    },
                )

            # The lock hears every final, an empty one included — a locked
            # language that stopped fitting shows up as empties and noise.
            if result is not None:
                self._observe_stt_language(session, result)

            if not text.strip():
                logger.debug("Empty transcription, skipping")
                return

            logger.debug("Transcription: %s", redact(text))

            # Send transcription to client UI (if backend supports it)
            backend = self._resolve_session_backend(session)
            if backend:
                await backend.send_transcription(session, text, "user")
            # Broadcast to other bridged participants
            await self._broadcast_bridge_transcription(session, text, room_id)

            # Fire ON_TRANSCRIPTION hooks (sync, can modify). With
            # pipeline_speakers the utterance carries the stage's speaker.
            speaker = await claimed_speaker(speaker_claim)
            tx_event = _transcription_event(
                session, text, result.language if result else None, speaker
            )
            transcription_result = await hooks.run_sync(HookTrigger.ON_TRANSCRIPTION, tx_event)

            if not transcription_result.allowed:
                logger.info("Transcription blocked by hook: %s", transcription_result.reason)
                return

            # Use potentially modified text
            final_text = _extract_transcription_text(transcription_result.event, text)
            speaker = _with_hook_attribution(speaker, transcription_result.event)
            self._record_user_turn(
                session,
                text,
                final_text,
                audio=audio,
                sample_rate=sample_rate,
                dtmf_seen=dtmf_seen,
            )

            # The user continued a turn whose response they have not heard:
            # that response goes, and this transcript is routed on its own.
            settled = True
            if not await self._supersede_unheard_turn(session):
                self._release_unheard_turn(session.id)

            # Turn detection: if configured, evaluate before routing
            turn_detector = self._pipeline_config.turn_detector if self._pipeline_config else None
            if turn_detector is not None:
                await self._evaluate_turn(
                    session,
                    final_text,
                    room_id,
                    hooks,
                    audio_bytes=audio,
                    speaker=speaker,
                    transcript=transcript,
                )
            else:
                # No turn detector — route immediately
                await self._route_text(session, final_text, room_id, speaker=speaker)

        except Exception as exc:
            logger.exception("Error processing speech end")
            await self._report_stt_error(session, room_id, exc)
        finally:
            if scope is not None and task is not None:
                scope.tasks.discard(task)
            active = scope is None or self._passage_sessions.get(session.id) is scope
            if active:
                transcript.settle()
            if active and not settled:
                # No transcript, blocked or failed: the held response plays.
                self._release_unheard_turn(session.id)
            if _vs_token is not None:
                reset_span(_vs_token)

    # -----------------------------------------------------------------
    # Batch STT (no VAD — caller controls when to transcribe)
    # -----------------------------------------------------------------

    # ~5 minutes at 16 kHz mono 16-bit PCM
    _MAX_BATCH_BUFFER_BYTES = 10 * 1024 * 1024

    def _on_processed_frame_for_batch(self, session: VoiceSession, frame: AudioFrame) -> None:
        """Accumulate processed frame into batch buffer."""
        with self._state_lock:
            buf = self._batch_audio_buffers.get(session.id)
            if buf is not None and buf.session is session:
                buf.append(frame, self._MAX_BATCH_BUFFER_BYTES)

    def _take_batch(self, buf: BatchBuffer) -> tuple[AudioFrame | None, bool]:
        with self._state_lock:
            if self._batch_audio_buffers.get(buf.session.id) is not buf:
                return None, False
            frame = buf.take()
            if frame is None:
                return None, False
            dtmf = self._tts_context is not None and self._tts_context.take_dtmf(buf.session.id)
            return frame, dtmf

    async def flush_stt(
        self,
        session: VoiceSession,
        *,
        route: bool = False,
    ) -> TranscriptionResult:
        """Transcribe accumulated batch audio and clear the buffer.

        Args:
            session: The voice session to flush.
            route: If ``True``, fire ON_SPEECH_END and ON_TRANSCRIPTION hooks
                and route the text through the inbound pipeline (same as VAD
                mode).  If ``False`` (default), return the result directly.

        Returns:
            The transcription result.

        Raises:
            RuntimeError: If the channel is not in batch mode.
        """
        if not self._batch_mode:
            raise RuntimeError("flush_stt() requires batch_mode=True")

        with self._state_lock:
            buf = self._batch_audio_buffers.get(session.id)
        if buf is None or buf.session is not session:
            return TranscriptionResult(text="", is_final=True)
        if self._inbound_offload is None:
            audio_frame, dtmf_seen = self._take_batch(buf)
        else:
            audio_frame, dtmf_seen = await self._inbound_offload.at_boundary(
                session.id, lambda: self._take_batch(buf)
            )
        if audio_frame is None:
            return TranscriptionResult(text="", is_final=True)
        if self._stt is None:
            raise RuntimeError("STT provider not configured")
        result = await self._stt.transcribe(audio_frame, **self._stt_call_kwargs(session.id))
        with self._state_lock:
            if self._batch_audio_buffers.get(session.id) is not buf:
                return result
        self._observe_stt_language(session, result)

        if route and result.text.strip():
            await self._route_batch(buf, result, audio_frame, dtmf_seen)
        return result

    async def _route_batch(
        self, buf: BatchBuffer, result: TranscriptionResult, frame: AudioFrame, dtmf_seen: bool
    ) -> None:
        session = buf.session
        with self._state_lock:
            binding = self._session_bindings.get(session.id)
        if not binding or not self._framework:
            return
        room_id, _ = binding
        hooks = RoomHooks(self._framework, room_id)
        await self._announce_speech_end(session, hooks)
        if self._batch_audio_buffers.get(session.id) is not buf:
            return
        event = TranscriptionEvent(session=session, text=result.text, language=result.language)
        decision = await hooks.run_sync(HookTrigger.ON_TRANSCRIPTION, event)
        if not decision.allowed or self._batch_audio_buffers.get(session.id) is not buf:
            return
        _note_unattributed(decision.event)
        text = _extract_transcription_text(decision.event, result.text)
        audio = None
        if (
            self._tts_context
            and self._tts_context.keeps_audio
            and not dtmf_seen
            and text == result.text
        ):
            audio = (
                frame.data
                if (frame.channels, frame.sample_width) == (1, 2)
                else await asyncio.to_thread(context_pcm, frame, session.id)
            )
        if self._batch_audio_buffers.get(session.id) is buf:
            self._record_user_turn(
                session,
                result.text,
                text,
                audio=audio,
                sample_rate=frame.sample_rate,
                dtmf_seen=dtmf_seen,
            )
            await self._route_text(session, text, room_id)

    def clear_stt_buffer(self, session: VoiceSession) -> int:
        """Discard the accumulated batch audio buffer.

        Like :meth:`flush_stt`, the clear takes its place among the
        microphone's frames: it discards every frame captured before the
        call, including those the inbound DSP pool is still processing,
        and none captured after it.

        Args:
            session: The voice session whose buffer to clear.

        Returns:
            Number of bytes buffered when called. With
            ``inbound_dsp_threads``, frames still being processed are
            discarded too but not counted.

        Raises:
            RuntimeError: If the channel is not in batch mode.
        """
        if not self._batch_mode:
            raise RuntimeError("clear_stt_buffer() requires batch_mode=True")

        offload = self._inbound_offload
        loop = self._frames_loop() if offload is not None else None
        with self._state_lock:
            buf = self._batch_audio_buffers.get(session.id)
            if buf is None or buf.session is not session:
                return 0
            if offload is None or loop is None:
                return buf.clear()
            buffered = len(buf.data)
        offload.call_at_boundary(session.id, loop, lambda: self._clear_batch(buf))
        return buffered

    def _frames_loop(self) -> asyncio.AbstractEventLoop | None:
        """The loop processed frames reach: the running one, else the cached one."""
        try:
            return asyncio.get_running_loop()
        except RuntimeError:
            return self._event_loop

    def _clear_batch(self, buf: BatchBuffer) -> None:
        with self._state_lock:
            if self._batch_audio_buffers.get(buf.session.id) is buf:
                buf.clear()

    def stt_buffer_size(self, session: VoiceSession) -> int:
        """Return the current batch buffer size in bytes.

        Returns 0 if the channel is not in batch mode or the session
        has no buffer.
        """
        with self._state_lock:
            buf = self._batch_audio_buffers.get(session.id)
            return len(buf.data) if buf is not None and buf.session is session else 0
