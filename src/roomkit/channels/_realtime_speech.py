"""Speech events, barge-in detection, and audio level hooks for RealtimeVoiceChannel."""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, runtime_checkable

from roomkit import _clock
from roomkit.channels._room_hooks import RoomHooks
from roomkit.models.enums import HookTrigger
from roomkit.telemetry.context import reset_span
from roomkit.voice.events import SpeakerChangeEvent

if TYPE_CHECKING:
    from roomkit.channels._session_ending import SessionEndings
    from roomkit.core.framework import RoomKit
    from roomkit.voice.backends.base import VoiceBackend
    from roomkit.voice.base import VoiceSession
    from roomkit.voice.pipeline.diarization.base import DiarizationResult
    from roomkit.voice.realtime.provider import RealtimeVoiceProvider

logger = logging.getLogger("roomkit.channels.realtime_voice")


class _MediaStream(NamedTuple):
    """Where a session's observation is reported, and the order it keeps
    there (RFC §9.3): both read when the observation is made, so that the
    session's end, or a later session under its id, cannot take its place."""

    room_id: str
    order: asyncio.Lock


@runtime_checkable
class RealtimeSpeechHost(Protocol):
    """Contract: capabilities a host class must provide for RealtimeSpeechMixin.

    Attributes provided by the host's ``__init__``:
        _state_lock: Guards mutable per-session state from concurrent access.
        _session_rooms: Maps session IDs to room IDs.
        _media_hook_locks: Serialize observations within each live session.
        _user_speaking: Whether the user is currently speaking per session.
        _audio_generation: Generation counter per session for stale audio detection.
        _audio_forward_count: Count of audio chunks forwarded per session.
        _barge_in_active: Session IDs with an active barge-in.
        _playback_started_at: Physical playback start time per session.
        _playback_position_ms: Actual assistant audio played per session.
        _last_assistant_text: Last assistant utterance per session.
        _session_resamplers: Per-session (inbound, outbound) resampler pairs.
        _has_pipeline_vad: Per-session flag — whether local pipeline VAD is active.
        _last_input_level_at: When each session last fired its input level hook.
        _last_output_level_at: When each session last fired its output level hook.
        _event_loop: Cached event loop for cross-thread scheduling.
        _framework: The RoomKit framework instance (or None).
        _provider: The realtime AI provider.
        _transport: The voice backend transport.

    Cross-mixin methods (implemented elsewhere in the MRO):
        _track_task: Schedule an async task with exception handling.
        _send_client_message: Send a JSON message to the client UI.
        _update_idle_event: Update the idle signaling event for a session.
        _rt_span_ctx: Get the telemetry span context for a session.
        _reset_outbound_resampler: Reset via the resample executor (audio mixin).
    """

    _state_lock: threading.Lock
    _session_rooms: dict[str, str]
    _media_hook_locks: dict[str, asyncio.Lock]
    _user_speaking: dict[str, bool]
    _audio_generation: dict[str, int]
    _audio_forward_count: dict[str, int]
    _barge_in_active: set[str]
    _playback_started_at: dict[str, float]
    _playback_position_ms: dict[str, float]
    _last_assistant_text: dict[str, str]
    _session_resamplers: dict[str, Any]
    _has_pipeline_vad: dict[str, bool]
    _last_input_level_at: dict[str, float]
    _last_output_level_at: dict[str, float]
    _event_loop: asyncio.AbstractEventLoop | None
    _framework: RoomKit | None
    _provider: RealtimeVoiceProvider
    _transport: VoiceBackend

    def _track_task(self, loop: Any, coro: Any, *, name: str) -> Any: ...

    def _track_kit_work(self, loop: Any, coro: Any, *, name: str) -> Any: ...

    async def _send_client_message(self, session: Any, message: dict[str, Any]) -> None: ...

    def _update_idle_event(self, session_id: str) -> None: ...

    def _rt_span_ctx(self, session_id: str) -> tuple[Any, Any]: ...

    def _reset_outbound_resampler(self, resamplers: Any) -> None: ...


class RealtimeSpeechMixin:
    """Speech event handling and audio level hooks for RealtimeVoiceChannel.

    Handles both provider-driven speech events (server-side VAD) and
    pipeline-driven speech events (local VAD).  Audio level hooks are
    colocated here because they are only fired from audio/speech paths.

    Host contract: :class:`RealtimeSpeechHost`.
    """

    _state_lock: threading.Lock
    _session_rooms: dict[str, str]
    _media_hook_locks: dict[str, asyncio.Lock]
    _user_speaking: dict[str, bool]
    _audio_generation: dict[str, int]
    _audio_forward_count: dict[str, int]
    _barge_in_active: set[str]
    _playback_started_at: dict[str, float]
    _playback_position_ms: dict[str, float]
    _last_assistant_text: dict[str, str]
    _session_resamplers: dict[str, Any]
    _has_pipeline_vad: dict[str, bool]
    _last_input_level_at: dict[str, float]
    _last_output_level_at: dict[str, float]
    _event_loop: asyncio.AbstractEventLoop | None
    _framework: RoomKit | None
    _provider: RealtimeVoiceProvider
    _transport: VoiceBackend

    _track_task: Any  # see RealtimeSpeechHost — cross-mixin
    _track_kit_work: Any  # see RealtimeSpeechHost — cross-mixin
    _send_client_message: Any  # see RealtimeSpeechHost — cross-mixin
    _update_idle_event: Any  # see RealtimeSpeechHost — cross-mixin
    _rt_span_ctx: Any  # see RealtimeSpeechHost — cross-mixin
    _begin_barge_in: Any  # see RealtimeAudioMixin
    _endings: SessionEndings
    _reset_outbound_resampler: Any  # see RealtimeSpeechHost — cross-mixin

    # -----------------------------------------------------------------
    # Provider speech events (server-side VAD)
    # -----------------------------------------------------------------

    def _on_provider_speech_start(self, session: VoiceSession) -> Any:
        """Handle speech start from provider's server-side VAD.

        When the channel has a local pipeline with VAD, speech events are
        driven locally — provider callbacks are ignored to prevent duplicates.

        Bumps the generation counter so pending send_audio tasks become
        stale, resets the outbound resampler to discard its buffered frame,
        and signals the transport to interrupt outbound audio.
        """
        if self._has_pipeline_vad.get(session.id, False):
            return
        self._endings.heard(session.id)
        if self._provider.full_duplex:
            # RFC §12.4.1: interruption belongs to the model. Its speech
            # events are observation only — hooks and the client indicator —
            # never the entry to the barge-in path below.
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
            self._track_kit_work(
                loop,
                self._handle_speech_event(session, "start", self._media_stream(session)),
                name=f"rt_speech_start:{session.id}",
            )
            return
        played_ms, _, _ = self._begin_barge_in(session)
        is_barge_in = played_ms is not None

        self._transport.interrupt(session)

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        if played_ms is not None:
            self._track_task(
                loop,
                self._provider.truncate_audio(session, played_ms),
                name=f"rt_truncate_audio:{session.id}",
            )

        # Send clear_audio IMMEDIATELY — before hooks or context building.
        # This is the primary barge-in UX signal: tells the client to flush
        # its playback buffer right now, not after hooks run.
        self._track_task(
            loop,
            self._send_client_message(session, {"type": "clear_audio"}),
            name=f"rt_clear_audio:{session.id}",
        )

        if is_barge_in:
            # The hook only: the kit's work, its close gives it the grace.
            self._track_kit_work(
                loop,
                self._fire_barge_in_hook(session, self._media_stream(session)),
                name=f"rt_barge_in:{session.id}",
            )

        self._track_kit_work(
            loop,
            self._handle_speech_event(session, "start", self._media_stream(session)),
            name=f"rt_speech_start:{session.id}",
        )

    def _on_provider_speech_end(self, session: VoiceSession) -> Any:
        """Handle speech end from provider's server-side VAD."""
        if self._has_pipeline_vad.get(session.id, False):
            return
        self._endings.heard(session.id)
        with self._state_lock:
            self._user_speaking[session.id] = False
            self._barge_in_active.discard(session.id)
        self._update_idle_event(session.id)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._track_kit_work(
            loop,
            self._handle_speech_event(session, "end", self._media_stream(session)),
            name=f"rt_speech_end:{session.id}",
        )

    # -----------------------------------------------------------------
    # Barge-in + speech hooks
    # -----------------------------------------------------------------

    async def _fire_barge_in_hook(
        self, session: VoiceSession, stream: _MediaStream | None
    ) -> None:
        """Fire ON_BARGE_IN when user interrupts AI playback."""
        if not self._framework or stream is None:
            return
        with self._state_lock:
            interrupted_text = self._last_assistant_text.get(session.id, "")
        try:
            from roomkit.voice.events import BargeInEvent

            event = BargeInEvent(
                session=session,
                interrupted_text=interrupted_text,
                audio_position_ms=0,
            )
            await self._ordered_media_hook(stream, HookTrigger.ON_BARGE_IN, event)
        except Exception:
            logger.exception("Error firing ON_BARGE_IN hook")

    def _media_stream(self, session: VoiceSession) -> _MediaStream | None:
        """The session's stream as its observation is made, ``None`` once it
        left its room; read in the callback, never in the task it starts."""
        with self._state_lock:
            return self._media_stream_locked(session.id)

    def _media_stream_locked(self, session_id: str) -> _MediaStream | None:
        """:meth:`_media_stream`, for a caller holding the state lock."""
        room_id = self._session_rooms.get(session_id)
        order = self._media_hook_locks.get(session_id)
        if not room_id or order is None:
            return None
        return _MediaStream(room_id, order)

    async def _ordered_media_hook(
        self, stream: _MediaStream, trigger: HookTrigger, event: Any
    ) -> None:
        """A later observation must not overtake a suspended hook (§9.3);
        one made before the session ended still runs once its turn comes."""
        if not self._framework or not self._framework.hook_engine.has_hooks(trigger):
            return
        async with stream.order:
            await RoomHooks(self._framework, stream.room_id).run_async(trigger, event)

    def _on_pipeline_speaker_change(
        self, session: VoiceSession, result: DiarizationResult
    ) -> None:
        """A speaker change from the pipeline's diarization stage (RFC §12.3.9).

        The pipeline decides what a change is — an unattributed result is
        none — and calls back on the loop; the hook runs as its own task, as
        the speech hooks do.
        """
        if result.speaker_id is None:
            return
        self._observe_pipeline_event(
            session,
            HookTrigger.ON_SPEAKER_CHANGE,
            SpeakerChangeEvent(
                session=session,
                speaker_id=result.speaker_id,
                confidence=result.confidence,
                is_new_speaker=result.is_new_speaker,
            ),
        )

    def _observe_pipeline_event(
        self, session: VoiceSession, trigger: HookTrigger, event: Any
    ) -> None:
        if not self._framework or not self._framework.hook_engine.has_hooks(trigger):
            return
        stream = self._media_stream(session)
        if stream is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._track_kit_work(
            loop,
            self._fire_pipeline_hook(session, stream, trigger, event),
            name=f"rt_{trigger.value}:{session.id}",
        )

    async def _fire_pipeline_hook(
        self, session: VoiceSession, stream: _MediaStream, trigger: HookTrigger, event: Any
    ) -> None:
        _, token = self._rt_span_ctx(session.id)
        try:
            await self._ordered_media_hook(stream, trigger, event)
        except Exception:
            logger.exception("Error firing %s for session %s", trigger, session.id)
        finally:
            if token is not None:
                reset_span(token)

    async def _handle_speech_event(
        self, session: VoiceSession, event_type: str, stream: _MediaStream | None
    ) -> None:
        """Fire speech hooks and publish ephemeral indicator."""
        if not self._framework or stream is None:
            return

        _, _tok = self._rt_span_ctx(session.id)
        try:
            trigger = (
                HookTrigger.ON_SPEECH_START if event_type == "start" else HookTrigger.ON_SPEECH_END
            )

            await self._ordered_media_hook(stream, trigger, session)

            await self._send_client_message(
                session,
                {
                    "type": "speaking",
                    "speaking": event_type == "start",
                    "who": "user",
                },
            )

        except Exception:
            logger.exception("Error handling speech %s for session %s", event_type, session.id)
        finally:
            if _tok is not None:
                reset_span(_tok)

    # -----------------------------------------------------------------
    # Audio level hooks
    # -----------------------------------------------------------------

    def _fire_audio_level_task(
        self, session: VoiceSession, level_db: float, trigger: HookTrigger
    ) -> None:
        """Schedule a task to fire an audio level hook for a session in a
        room, at most every 100 ms per session and direction (RFC §12.5).

        The 100 ms are measured on the media clock (``roomkit._clock``), the
        real one by default. Works from both the event-loop thread and foreign
        threads (a transport's playback callback): the session's room is read,
        and its throttle timestamp compared and written, under the state lock,
        so a level that arrives once the session ended leaves no entry behind.
        """
        last_fired = (
            self._last_input_level_at
            if trigger == HookTrigger.ON_INPUT_AUDIO_LEVEL
            else self._last_output_level_at
        )
        now = _clock.monotonic()
        with self._state_lock:
            stream = self._media_stream_locked(session.id)
            if stream is None or now - last_fired.get(session.id, 0.0) < 0.1:
                return
            last_fired[session.id] = now
        if not self._framework:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            cached = self._event_loop
            if cached is not None and cached.is_running():
                cached.call_soon_threadsafe(
                    self._create_audio_level_task, session, level_db, stream, trigger
                )
            return
        self._event_loop = loop
        self._create_audio_level_task(session, level_db, stream, trigger)

    def _create_audio_level_task(
        self,
        session: VoiceSession,
        level_db: float,
        stream: _MediaStream,
        trigger: HookTrigger,
    ) -> None:
        """Create the audio level hook task (must be called on the event loop thread)."""
        self._track_kit_work(
            asyncio.get_running_loop(),
            self._fire_audio_level(session, level_db, stream, trigger),
            name=f"rt_audio_level:{session.id}",
        )

    async def _fire_audio_level(
        self,
        session: VoiceSession,
        level_db: float,
        stream: _MediaStream,
        trigger: HookTrigger,
    ) -> None:
        """Fire an ON_INPUT_AUDIO_LEVEL or ON_OUTPUT_AUDIO_LEVEL hook."""
        if not self._framework:
            return
        # Levels stream off the audio thread until the very last frame, so
        # a few are always in flight when close() seals the store.  A level
        # during teardown carries nothing — skip without the alarm bell.
        if getattr(self._framework, "_resource_leases_sealed", False):
            return
        # Return before the span and the event when no hook listens: levels
        # arrive once per frame.
        if not self._framework.hook_engine.has_hooks(trigger):
            return
        from roomkit.core.exceptions import RoomKitError

        _, _tok = self._rt_span_ctx(session.id)
        try:
            from roomkit.voice.events import AudioLevelEvent

            event = AudioLevelEvent(session=session, level_db=level_db)
            await self._ordered_media_hook(stream, trigger, event)
        except RoomKitError:
            # The seal check above races close(): an event past the check
            # can still find the store sealed inside _build_context.
            logger.debug("%s hook skipped: framework closing", trigger)
        except Exception:
            logger.exception("Error firing %s hook", trigger)
        finally:
            if _tok is not None:
                reset_span(_tok)
