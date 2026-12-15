"""Audio inbound/outbound paths for RealtimeVoiceChannel."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from roomkit.channels._realtime_tool_calls import audio_starts_answer
from roomkit.channels._voice_pipeline import _binding_allows_microphone
from roomkit.models.enums import HookTrigger
from roomkit.voice.audio_frame import AudioFrame
from roomkit.voice.base import VoiceSessionState
from roomkit.voice.events import VADAudioLevelEvent, VADSilenceEvent
from roomkit.voice.pipeline.resampler.sinc import SincResamplerProvider
from roomkit.voice.pipeline.vad.base import VADEvent, VADEventType
from roomkit.voice.utils import pcm16_has_activity, rms_db

if TYPE_CHECKING:
    from roomkit.channels._realtime_speech import _MediaStream
    from roomkit.channels._session_ending import SessionEndings
    from roomkit.core.framework import RoomKit
    from roomkit.voice.backends.base import VoiceBackend
    from roomkit.voice.base import VoiceSession
    from roomkit.voice.pipeline.engine import AudioPipeline
    from roomkit.voice.realtime.provider import RealtimeVoiceProvider

logger = logging.getLogger("roomkit.channels.realtime_voice")


def resampler_class(session_id: str) -> type[Any]:
    """The resampler a realtime session uses: the windowed sinc, the pipeline's default.

    With NumPy each frame is a matrix product that releases the GIL; without
    it, its pure-Python path keeps the audio correct but can starve realtime
    pacing. A session gets one instance each way. The outbound one is flushed
    at a response's end and reset by a barge-in, so a response never opens
    with the end of another.
    """
    try:
        import numpy  # noqa: F401 - only whether it is there
    except ImportError:
        logger.warning(
            "numpy unavailable — falling back to the pure-Python "
            "sinc resampler for session %s. Realtime pacing may "
            "underrun under load; install numpy for GIL-releasing "
            "resampling.",
            session_id,
        )
    return SincResamplerProvider


# Outbound audio chunks a session may have queued before the bound bites.
# At 20 ms per chunk this is ~10 s of speech; a transport further behind than
# that is not going to catch up, it has stopped reading.
_MAX_QUEUED_AUDIO_CHUNKS = 500

# How often a session that is dropping is logged, in dropped chunks. A backlog
# that is full drops continuously, so per-chunk logging would bury the process.
_DROP_LOG_INTERVAL = 100

# The transport is accepted before the AI provider finishes its handshake, so
# real callers (notably SIP) can already be speaking.  Keep at most roughly
# thirty seconds of 16 kHz mono PCM while the provider connects; a dead
# handshake must not turn microphone input into an unbounded allocation.
_MAX_PRECONNECT_AUDIO_BYTES = 1024 * 1024


@runtime_checkable
class RealtimeAudioHost(Protocol):
    """Contract: capabilities a host class must provide for RealtimeAudioMixin.

    Attributes provided by the host's ``__init__``:
        _state_lock: Guards mutable per-session state from concurrent access.
        _session_bindings: Per-session channel binding info.
        _session_resamplers: Per-session (inbound, outbound) resampler pairs.
        _resample_executor: Single-thread executor that owns every resampler
            state mutation (resample/flush/reset/close). One thread = FIFO,
            so frame order and state integrity hold without locking, and the
            event loop stays free to pace RTP while a resample runs.
        _session_transport_rates: Negotiated transport sample rate per session.
        _recording_tracks: Per-session recording track and room ID.
        _audio_forward_count: Count of audio chunks forwarded per session.
        _audio_generation: Generation counter per session for stale audio detection.
        _input_sample_rate: Provider input sample rate.
        _output_sample_rate: Provider output sample rate.
        _pipeline: The active audio pipeline instance (or None).
        _provider: The realtime voice provider.
        _transport: The voice backend transport.
        _framework: The RoomKit framework instance (or None).
        _recording: Recording configuration.
        _user_speaking: Whether the user is currently speaking per session.
        _provider_idle: Whether provider generation is idle per session.
        _user_turn_start_at: Wall-clock of the last user-turn start, per session.
        _barge_in_active: Session IDs with an active barge-in.
        _barge_in_guard_ms: Initial playback interval hidden from provider VAD.
        _playback_started_at: Physical playback start time per session.
        _playback_position_ms: Actual assistant audio played per session.

    Cross-mixin methods (implemented elsewhere in the MRO):
        _track_task: Schedule an async task with exception handling.
        _track_kit_work: Schedule a task that runs a session's hooks, held
            by the kit as its work.
        _fire_audio_level_task: Fire audio level hooks (from RealtimeSpeechMixin).
        _update_idle_event: Update the idle signaling event for a session.
        _media_stream: A session's room and hook order, read as an
            observation is made (from RealtimeSpeechMixin).
        _fire_barge_in_hook: Fire barge-in hook (from RealtimeSpeechMixin).
        _handle_speech_event: Handle speech start/end events (from RealtimeSpeechMixin).
        _send_client_message: Send a JSON message to the client UI.
    """

    _state_lock: threading.Lock
    _session_bindings: dict[str, Any]
    _session_resamplers: dict[str, Any]
    _resample_executor: ThreadPoolExecutor | None
    _session_transport_rates: dict[str, int]
    _session_transport_output_rates: dict[str, int]
    _session_pipeline_rates: dict[str, int]
    _recording_tracks: dict[str, Any]
    _audio_forward_count: dict[str, int]
    _audio_generation: dict[str, int]
    _audio_send_queues: dict[str, asyncio.Queue[Any]]
    _audio_dropped: dict[str, int]
    _audio_send_workers: dict[str, Any]
    _preconnect_audio: dict[str, list[tuple[bool, bytes, float]]]
    _preconnect_audio_bytes: dict[str, int]
    _preconnect_audio_dropped: set[str]
    _sessions: dict[str, Any]
    _input_sample_rate: int
    _output_sample_rate: int
    _transport_sample_rate: int | None
    _pipeline: AudioPipeline | None
    _provider: RealtimeVoiceProvider
    _transport: VoiceBackend
    _framework: RoomKit | None
    _recording: Any
    _user_speaking: dict[str, bool]
    _provider_idle: dict[str, bool]
    _user_turn_start_at: dict[str, Any]
    _barge_in_active: set[str]
    _barge_in_guard_ms: int
    _playback_started_at: dict[str, float]
    _playback_position_ms: dict[str, float]
    _playback_buffer: dict[str, tuple[float, float]]

    def _track_task(self, loop: Any, coro: Any, *, name: str) -> Any: ...

    def _track_kit_work(self, loop: Any, coro: Any, *, name: str) -> Any: ...

    def _fire_audio_level_task(self, session: Any, level_db: float, trigger: Any) -> None: ...

    def _update_idle_event(self, session_id: str) -> None: ...

    def _observe_pipeline_event(
        self, session: VoiceSession, trigger: HookTrigger, event: Any
    ) -> None: ...

    def _media_stream(self, session: VoiceSession) -> _MediaStream | None: ...

    async def _fire_barge_in_hook(self, session: Any, stream: _MediaStream | None) -> None: ...

    async def _handle_speech_event(
        self, session: Any, event_type: str, stream: _MediaStream | None
    ) -> None: ...

    async def _send_client_message(self, session: Any, message: dict[str, Any]) -> None: ...


class RealtimeAudioMixin:
    """Inbound/outbound audio paths, recording, and resampling.

    Handles both the pipeline path (when ``pipeline=`` is configured)
    and the direct path (when no pipeline — backward compatibility).

    Host contract: :class:`RealtimeAudioHost`.
    """

    _state_lock: threading.Lock
    _session_bindings: dict[str, Any]
    _session_resamplers: dict[str, Any]
    _resample_executor: ThreadPoolExecutor | None
    _session_transport_rates: dict[str, int]
    _session_transport_output_rates: dict[str, int]
    _session_pipeline_rates: dict[str, int]
    _recording_tracks: dict[str, Any]
    _audio_forward_count: dict[str, int]
    _audio_generation: dict[str, int]
    _audio_send_queues: dict[str, asyncio.Queue[Any]]
    _audio_dropped: dict[str, int]
    _audio_send_workers: dict[str, Any]
    _preconnect_audio: dict[str, list[tuple[bool, bytes, float]]]
    _preconnect_audio_bytes: dict[str, int]
    _preconnect_audio_dropped: set[str]
    _sessions: dict[str, Any]
    _input_sample_rate: int
    _output_sample_rate: int
    _transport_sample_rate: int | None
    _pipeline: AudioPipeline | None
    _provider: RealtimeVoiceProvider
    _endings: SessionEndings
    _transport: VoiceBackend
    _framework: RoomKit | None
    _recording: Any
    _user_speaking: dict[str, bool]
    _provider_idle: dict[str, bool]
    _user_turn_start_at: dict[str, Any]
    _barge_in_active: set[str]
    _barge_in_guard_ms: int
    _playback_started_at: dict[str, float]
    _playback_position_ms: dict[str, float]
    _playback_buffer: dict[str, tuple[float, float]]

    _note_provider_output: Any
    _track_task: Any  # see RealtimeAudioHost — cross-mixin
    _track_kit_work: Any  # see RealtimeAudioHost — cross-mixin
    _pipeline_submit_inbound: Any  # see VoicePipelineMixin — cross-mixin
    _flush_and_signal_end: Any  # see RealtimeResponseMixin — cross-mixin
    _fire_audio_level_task: Any  # see RealtimeAudioHost — cross-mixin
    _update_idle_event: Any  # see RealtimeAudioHost — cross-mixin
    _observe_pipeline_event: Any  # see RealtimeAudioHost — cross-mixin
    _media_stream: Any  # see RealtimeAudioHost — cross-mixin
    _fire_barge_in_hook: Any  # see RealtimeAudioHost — cross-mixin
    _handle_speech_event: Any  # see RealtimeAudioHost — cross-mixin
    _send_client_message: Any  # see RealtimeAudioHost — cross-mixin

    # -----------------------------------------------------------------
    # Off-loop resampling
    # -----------------------------------------------------------------

    def _get_resample_executor(self) -> ThreadPoolExecutor:
        """Lazily create the channel's single-thread resample executor.

        Dedicated (not the loop's default executor) so a 20 ms-budget audio
        frame never queues behind unrelated host work; single-thread so jobs
        run FIFO — frame order and resampler-state integrity hold without
        locking. Only ever called from the event loop thread, so the lazy
        init needs no guard.
        """
        if self._resample_executor is None:
            self._resample_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="rk-resample"
            )
        return self._resample_executor

    async def _run_in_resample_executor(self, fn: Any, *args: Any) -> Any:
        """Run a resampler-state mutation (resample/flush) in the executor."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._get_resample_executor(), fn, *args)

    def _reset_outbound_resampler(self, resamplers: tuple[Any, Any] | None) -> None:
        """Reset the outbound resampler through the resample executor.

        FIFO behind any in-flight resample, so the reset never races state
        mutation. Stale outputs are discarded by the generation check in
        ``_send_outbound_audio``. Direct call when no executor exists — no
        resample ever ran, so there is nothing to race.
        """
        if not resamplers:
            return
        ex = self._resample_executor
        if ex is not None:
            ex.submit(resamplers[1].reset)
        else:
            resamplers[1].reset()

    async def _resample_off_loop(
        self,
        resampler: Any,
        frame: Any,
        target_rate: int,
        *,
        direction: str,
        stream: str,
    ) -> Any:
        """Resample one frame in the executor, warning past a 20 ms budget.

        The measured time is the executor round-trip (queue wait + compute):
        past 20 ms — one RTP frame — the resampler is not keeping up with
        real time, even though the event loop itself stays free.
        """
        src_rate = frame.sample_rate
        in_bytes = len(frame.data)
        t0 = time.monotonic()
        result = await self._run_in_resample_executor(
            resampler.resample, frame, target_rate, 1, 2, stream
        )
        dt_ms = (time.monotonic() - t0) * 1000
        if dt_ms > 20.0:
            logger.warning(
                "%s resample slow: %.1fms in_bytes=%d rate=%d→%d",
                direction,
                dt_ms,
                in_bytes,
                src_rate,
                target_rate,
            )
        return result

    # -----------------------------------------------------------------
    # Recording setup
    # -----------------------------------------------------------------

    def _wire_realtime_recording(self, room_id: str, session: VoiceSession) -> None:
        """Wire room-level audio recording for a realtime voice session.

        Registers a single audio track that receives both mic input and
        AI output.  The recorder injects silence to fill gaps between
        speech segments, keeping the audio stream continuous and in sync
        with video.
        """
        if self._recording is None or not self._recording.audio:
            return
        if not self._framework:
            return

        mgr = self._framework._room_recorder_mgr
        if not mgr.has_recorders(room_id):
            return

        from roomkit.recorder.base import RecordingTrack

        audio_track = RecordingTrack(
            id=f"audio:{session.id}",
            kind="audio",
            channel_id=self.channel_id,  # ty: ignore[unresolved-attribute]
            # The recorder's only source for who said what (RFC §12.11).
            participant_id=session.participant_id,
            codec="pcm_s16le",
            sample_rate=self._output_sample_rate,
        )
        mgr.on_track_added(room_id, audio_track)

        with self._state_lock:
            self._recording_tracks[session.id] = (audio_track, room_id)

        logger.info(
            "Realtime recording wired for session %s (rate=%dHz)",
            session.id,
            self._output_sample_rate,
        )

    def _end_recording_track(self, session_id: str) -> None:
        """End a session's room recording track: each recording flushes it,
        and a recording that starts later is not told of it."""
        rec = self._recording_tracks.pop(session_id, None)
        if rec is not None and self._framework:
            track, room_id = rec
            self._framework._room_recorder_mgr.on_track_removed(room_id, track)

    # -----------------------------------------------------------------
    # Pipeline audio path (active when pipeline= is configured)
    # -----------------------------------------------------------------

    def _pipeline_on_audio_received(
        self,
        session: VoiceSession,
        frame: AudioFrame | bytes,
    ) -> None:
        """Handle raw audio from transport — gate by binding, feed pipeline.

        Overrides the mixin's default to use RealtimeVoiceChannel's
        binding format (``_session_bindings[sid]`` -> ChannelBinding, not
        a tuple).
        """
        with self._state_lock:
            if not _binding_allows_microphone(self._session_bindings.get(session.id)):
                return

        # Voice backends deliver AudioFrame, while realtime transports
        # (WebSocket, SIP and FastRTC) intentionally expose raw PCM bytes.
        # Normalize that transport contract at the channel boundary before
        # entering a pipeline whose stages require format metadata.
        if isinstance(frame, bytes):
            with self._state_lock:
                negotiated_rate = self._session_transport_rates.get(session.id)
            transport_rate = (
                negotiated_rate
                or session.metadata.get("transport_sample_rate")
                or self._transport_sample_rate
                or self._input_sample_rate
            )
            frame = AudioFrame(
                data=frame,
                sample_rate=transport_rate,
                channels=1,
                sample_width=2,
            )

        self._pipeline_submit_inbound(session, frame)

    def _on_pipeline_processed_frame(
        self,
        session: VoiceSession,
        frame: AudioFrame,
    ) -> None:
        """Forward processed audio from pipeline to provider.

        Called for every frame after pipeline processing (AEC, denoiser,
        etc.).  Snapshots per-session state, then hands the frame to a task
        so inbound resampling runs off the event loop; task-creation order
        plus the single-thread resample executor keep frames in order.
        """
        # The pipeline's own rate (its contract's internal format), which may
        # differ from the transport's; kept for frames buffered pre-connect.
        with self._state_lock:
            self._session_pipeline_rates[session.id] = frame.sample_rate
        if self._buffer_preconnect_audio(session, frame.data, processed=True):
            return
        if not self._can_forward_client_audio(session):
            return

        with self._state_lock:
            rec = self._recording_tracks.get(session.id)

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._track_task(
            loop,
            self._forward_pipeline_frame(session, frame.data, frame.sample_rate, rec),
            name=f"rt_send_audio:{session.id}",
        )

    def _pipeline_inbound_resampler(self, session_id: str) -> Any:
        """The session's inbound resampler, created when a frame first needs it.

        A pipeline running at its own rate needs one even when the transport
        already matches the provider, the case session start creates none for.
        """
        with self._state_lock:
            resamplers = self._session_resamplers.get(session_id)
            if resamplers is None:
                cls = resampler_class(session_id)
                resamplers = (cls(), cls())
                self._session_resamplers[session_id] = resamplers
        return resamplers[0]

    async def _forward_pipeline_frame(
        self,
        session: VoiceSession,
        audio: bytes,
        source_rate: int,
        rec: Any,
    ) -> None:
        """Resample (off-loop), tap recording, send pipeline audio to provider.

        *source_rate* is the processed frame's own rate: the transport's, or
        the pipeline contract's internal rate when it has one (Section 12.4:
        the pipeline normalizes the format for the provider).
        """
        if not self._can_forward_client_audio(session):
            return
        # Inbound resampling: frame rate -> provider rate (e.g. SIP 8kHz -> 16kHz,
        # or a 16 kHz pipeline in front of a 24 kHz provider)
        if source_rate != self._input_sample_rate:
            f = AudioFrame(data=audio, sample_rate=source_rate, channels=1, sample_width=2)
            f = await self._resample_off_loop(
                self._pipeline_inbound_resampler(session.id),
                f,
                self._input_sample_rate,
                direction="inbound",
                stream=session.id,
            )
            audio = f.data

        if not self._can_forward_client_audio(session):
            return
        # Recording tap: send processed mic audio to room recorder
        if rec is not None and self._framework is not None:
            audio_track, rec_room_id = rec
            self._framework._room_recorder_mgr.on_data(
                rec_room_id, audio_track, audio, time.monotonic() * 1000
            )

        # Provider-side VAD (notably OpenAI Realtime) cancels an active
        # response as soon as it sees speech. At physical speaker onset the
        # AEC filter may need a short convergence interval, so keep processing
        # real capture through AEC/NS but send equal-duration silence to the
        # provider during the configured interruption guard. Keeping the byte
        # count preserves the provider's input timeline.
        audio = self._guard_provider_input(session, audio)

        self._fire_audio_level_task(
            session,
            rms_db(audio),
            HookTrigger.ON_INPUT_AUDIO_LEVEL,
        )
        await self._provider.send_audio(session, audio)

    def _guard_provider_input(self, session: VoiceSession, audio: bytes) -> bytes:
        """Hide AEC onset convergence from provider-side VAD.

        The boundary is based on actual transport playback rather than queued
        provider audio. Transports without playback callbacks leave the guard
        inactive because their physical playback time is unknown.
        """
        if self._barge_in_guard_ms <= 0:
            return audio

        with self._state_lock:
            started_at = self._playback_started_at.get(session.id)
        if started_at is None:
            return audio

        elapsed_ms = (time.monotonic() - started_at) * 1000
        if elapsed_ms >= self._barge_in_guard_ms:
            return audio
        return b"\x00" * len(audio)

    # -----------------------------------------------------------------
    # Pipeline VAD callbacks
    # -----------------------------------------------------------------

    def _on_pipeline_vad_event(
        self,
        session: VoiceSession,
        vad_event: VADEvent,
    ) -> None:
        """Handle VAD events from the local pipeline.

        SPEECH_START triggers barge-in detection + activityStart to provider.
        SPEECH_END triggers activityEnd to provider.
        """
        logger.info(
            "[VAD] %s (session %s, confidence=%.2f)",
            vad_event.type.name,
            session.id,
            vad_event.confidence or 0.0,
        )
        match vad_event.type:
            case VADEventType.SPEECH_START:
                self._on_pipeline_speech_start(session)
            case VADEventType.SPEECH_END:
                self._on_pipeline_speech_end(session)
            case VADEventType.SILENCE:
                self._observe_pipeline_event(
                    session,
                    HookTrigger.ON_VAD_SILENCE,
                    VADSilenceEvent(
                        session=session, silence_duration_ms=int(vad_event.duration_ms or 0)
                    ),
                )
            case VADEventType.AUDIO_LEVEL:
                self._observe_pipeline_event(
                    session,
                    HookTrigger.ON_VAD_AUDIO_LEVEL,
                    VADAudioLevelEvent(
                        session=session,
                        level_db=vad_event.level_db or 0.0,
                        is_speech=vad_event.confidence is not None and vad_event.confidence > 0.5,
                    ),
                )

    def _begin_barge_in(self, session: VoiceSession) -> tuple[int | None, bool, int]:
        """Retire queued audio and snapshot played position for either VAD path."""
        now = time.monotonic()
        self._endings.cut(session.id)
        transport_playing = self._transport.is_playing(session)
        with self._state_lock:
            started_at = self._playback_started_at.pop(session.id, None)
            position = self._playback_position_ms.pop(session.id, 0.0)
            buffered = self._playback_buffer.pop(session.id, None)
            responding = not self._provider_idle.get(session.id, True)
            forwarded = self._audio_forward_count.pop(session.id, 0)
            is_barge_in = started_at is not None or forwarded > 0 or transport_playing
            if buffered is not None:
                lead_ms, measured_at = buffered
                position = max(0.0, position - max(0.0, lead_ms - (now - measured_at) * 1000))
            elif position <= 0 and started_at is not None:
                position = max(0.0, (now - started_at) * 1000)
            self._user_speaking[session.id] = True
            self._audio_generation[session.id] = self._audio_generation.get(session.id, 0) + 1
            if is_barge_in:
                self._barge_in_active.add(session.id)
            self._reset_outbound_resampler(self._session_resamplers.get(session.id))
            if self._pipeline is not None:
                # The cut response's end must not open the next one.
                self._pipeline._end_outbound(session.id)
            queue = self._audio_send_queues.get(session.id)
            if queue is not None:
                endings: list[Any] = []
                while not queue.empty():
                    item = queue.get_nowait()
                    if item is None or item[0] == "eor":
                        endings.append(item)
                for item in endings:
                    queue.put_nowait(item)
        self._update_idle_event(session.id)
        return (round(position) if is_barge_in else None), responding, forwarded

    def _on_pipeline_speech_start(self, session: VoiceSession) -> None:
        """Handle speech start from local pipeline VAD."""
        self._endings.heard(session.id)
        with self._state_lock:
            self._user_turn_start_at[session.id] = datetime.now(UTC)
        if self._provider.full_duplex:
            # RFC §12.4.1: on a full-duplex session the pipeline VAD is
            # observation only — speech hooks and the client indicator, no
            # barge-in, no playback flush, no activity signal. The model hears
            # the overlap itself and decides what to do with it.
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
            self._track_task(
                loop,
                self._handle_speech_event(session, "start", self._media_stream(session)),
                name=f"rt_speech_start:{session.id}",
            )
            return
        played_ms, provider_was_responding, fwd_count = self._begin_barge_in(session)
        is_barge_in = played_ms is not None

        logger.info(
            "[BARGE-IN] speech_start → interrupt (session %s, "
            "is_barge_in=%s, forwarded=%d chunks)",
            session.id,
            is_barge_in,
            fwd_count,
        )
        self._transport.interrupt(session)

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        if played_ms is not None:
            self._track_task(
                loop,
                self._interrupt_and_truncate_provider(
                    session,
                    played_ms,
                    cancel_response=provider_was_responding,
                ),
                name=f"rt_provider_barge_in:{session.id}",
            )

        # Send clear_audio IMMEDIATELY — before hooks or context building.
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

        self._track_task(
            loop,
            self._handle_speech_event(session, "start", self._media_stream(session)),
            name=f"rt_speech_start:{session.id}",
        )

        self._track_task(
            loop,
            self._provider.send_activity_start(session),
            name=f"rt_activity_start:{session.id}",
        )

    async def _interrupt_and_truncate_provider(
        self,
        session: VoiceSession,
        played_ms: int,
        *,
        cancel_response: bool,
    ) -> None:
        """Keep provider cancellation and context truncation wire-ordered."""
        if cancel_response:
            await self._provider.interrupt(session)
        await self._provider.truncate_audio(session, played_ms)

    def _on_pipeline_speech_end(self, session: VoiceSession) -> None:
        """Handle speech end from local pipeline VAD."""
        self._endings.heard(session.id)
        with self._state_lock:
            self._user_speaking[session.id] = False
            self._barge_in_active.discard(session.id)
        self._update_idle_event(session.id)

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        self._track_task(
            loop,
            self._handle_speech_event(session, "end", self._media_stream(session)),
            name=f"rt_speech_end:{session.id}",
        )

        if self._provider.full_duplex:
            return
        self._track_task(
            loop,
            self._provider.send_activity_end(session),
            name=f"rt_activity_end:{session.id}",
        )

    # -----------------------------------------------------------------
    # Direct audio path (active when no pipeline is configured)
    # -----------------------------------------------------------------

    def _on_client_audio(self, session: VoiceSession, audio: AudioFrame | bytes) -> Any:
        """Forward client audio to provider."""
        if not isinstance(audio, bytes):
            audio = audio.data

        enqueued_at = time.monotonic()
        if self._buffer_preconnect_audio(
            session,
            audio,
            processed=False,
            enqueued_at=enqueued_at,
        ):
            return

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._track_task(
            loop,
            self._forward_client_audio(session, audio, enqueued_at),
            name=f"rt_client_audio:{session.id}",
        )

    def _pipeline_retains(self, session: VoiceSession) -> bool:
        """While its provider connects, a session's audio is retained whole
        (RFC §12.4), a capture source's replay with it (§12.12).

        Only up to the pre-connect buffer's cap: past it the buffer drops the
        audio anyway, and a handshake that never completes must not grow the
        DSP pool's queue by every frame.
        """
        with self._state_lock:
            return (
                session.id in self._preconnect_audio
                and session.id not in self._preconnect_audio_dropped
            )

    def _buffer_preconnect_audio(
        self,
        session: VoiceSession,
        audio: bytes,
        *,
        processed: bool,
        enqueued_at: float | None = None,
    ) -> bool:
        """Buffer transport audio while this session's provider connects.

        Membership in ``_preconnect_audio`` is the handshake flag.  Provider
        implementations update ``session.state`` themselves, sometimes just
        before ``connect()`` returns, so the enum alone cannot close the race.
        """
        dropped = False
        with self._state_lock:
            pending = self._preconnect_audio.get(session.id)
            if pending is None:
                return False
            used = self._preconnect_audio_bytes.get(session.id, 0)
            if used + len(audio) > _MAX_PRECONNECT_AUDIO_BYTES:
                first_drop = session.id not in self._preconnect_audio_dropped
                self._preconnect_audio_dropped.add(session.id)
                dropped = True
            else:
                pending.append(
                    (
                        processed,
                        bytes(audio),
                        enqueued_at if enqueued_at is not None else time.monotonic(),
                    )
                )
                self._preconnect_audio_bytes[session.id] = used + len(audio)
                first_drop = False
        if dropped and first_drop:
            logger.warning(
                "Pre-connect audio buffer full for session %s (%d bytes); dropping input",
                session.id,
                _MAX_PRECONNECT_AUDIO_BYTES,
            )
        return True

    async def _flush_preconnect_audio(self, session: VoiceSession) -> None:
        """Forward every handshake frame in order, including frames arriving mid-flush."""
        while True:
            with self._state_lock:
                pending = self._preconnect_audio.get(session.id)
                if pending is None:
                    return
                batch = list(pending)
                pending.clear()
                self._preconnect_audio_bytes[session.id] = 0
                if not batch:
                    # Removing the key under the same lock atomically switches
                    # subsequent callbacks to the normal live path.
                    self._preconnect_audio.pop(session.id, None)
                    self._preconnect_audio_bytes.pop(session.id, None)
                    self._preconnect_audio_dropped.discard(session.id)
                    return

            for processed, audio, enqueued_at in batch:
                if processed:
                    with self._state_lock:
                        source_rate = self._session_pipeline_rates.get(
                            session.id, self._input_sample_rate
                        )
                        rec = self._recording_tracks.get(session.id)
                    await self._forward_pipeline_frame(session, audio, source_rate, rec)
                else:
                    await self._forward_client_audio(session, audio, enqueued_at)

    def _can_forward_client_audio(self, session: VoiceSession) -> bool:
        """Allow a provider to buffer reconnect input, with the same permissions."""
        if session.state not in (VoiceSessionState.ACTIVE, VoiceSessionState.CONNECTING):
            return False
        with self._state_lock:
            return _binding_allows_microphone(self._session_bindings.get(session.id))

    async def _forward_client_audio(
        self,
        session: VoiceSession,
        audio: bytes,
        enqueued_at: float = 0.0,
    ) -> None:
        if not self._can_forward_client_audio(session):
            return
        with self._state_lock:
            resamplers = self._session_resamplers.get(session.id)
            transport_rate = self._session_transport_rates.get(session.id)
            rec = self._recording_tracks.get(session.id)
        try:
            if resamplers and transport_rate and transport_rate != self._input_sample_rate:
                from roomkit.voice.audio_frame import AudioFrame as _AudioFrame

                frame = _AudioFrame(
                    data=audio,
                    sample_rate=transport_rate,
                    channels=1,
                    sample_width=2,
                )
                frame = await self._resample_off_loop(
                    resamplers[0],
                    frame,
                    self._input_sample_rate,
                    direction="inbound",
                    stream=session.id,
                )
                audio = frame.data

            if not self._can_forward_client_audio(session):
                return
            # Recording belongs after handshake buffering and resampling so
            # early caller audio is captured exactly once in provider format.
            if rec is not None and self._framework is not None:
                audio_track, rec_room_id = rec
                self._framework._room_recorder_mgr.on_data(
                    rec_room_id,
                    audio_track,
                    audio,
                    enqueued_at * 1000,
                )

            self._fire_audio_level_task(
                session,
                rms_db(audio),
                HookTrigger.ON_INPUT_AUDIO_LEVEL,
            )
            await self._provider.send_audio(session, audio)
        except Exception:
            if session.state == VoiceSessionState.ACTIVE:
                logger.exception("Error forwarding client audio for session %s", session.id)

    # -----------------------------------------------------------------
    # Outbound audio (provider -> transport)
    # -----------------------------------------------------------------

    def _on_provider_audio(self, session: VoiceSession, audio: bytes) -> None:
        """Snapshot session state and enqueue provider audio for the send worker.

        Returns ``None`` so the provider's ``_fire_audio_callbacks`` does not
        await anything — the receive loop is never blocked. Each session has
        one resident send worker draining a FIFO queue: frame order is
        preserved by construction, and a 50 chunks/s burst costs queue puts
        instead of one task creation per 20 ms chunk.

        Each item captures the current generation counter so that chunks
        enqueued before an interrupt are silently discarded.
        """
        if audio_starts_answer(self._provider.full_duplex, audio):
            self._note_provider_output(session.id)
        with self._state_lock:
            if session.id not in self._sessions:
                return
            # Drop outbound audio while user is speaking — prevents new
            # provider chunks from refilling the transport buffer after
            # interrupt() flushed it during barge-in.
            if self._user_speaking.get(session.id, False):
                logger.debug("[BARGE-IN] dropping outbound audio (user speaking)")
                return
            resamplers = self._session_resamplers.get(session.id)
            transport_rate = self._session_transport_output_rates.get(session.id)
            gen = self._audio_generation.get(session.id, 0)
            binding = self._session_bindings.get(session.id)
            if binding is not None and binding.output_muted:
                return
            # Counted at acceptance (not after the off-loop resample) so the
            # count is settled before response-end telemetry snapshots it.
            self._audio_forward_count[session.id] = (
                self._audio_forward_count.get(session.id, 0) + 1
            )
            queue = self._audio_send_queues.get(session.id)
            spawn_worker = queue is None
            if queue is None:
                queue = asyncio.Queue()
                self._audio_send_queues[session.id] = queue

        # Bounded, because nothing else bounds it. The producer is a
        # synchronous provider callback that cannot be back-pressured — it
        # returns immediately by contract — so if the transport stops draining
        # (a client that stopped reading its socket) the queue grows for as
        # long as the provider keeps talking, at ~48 KB/s, while the provider
        # goes on billing for audio nobody will hear.
        #
        # The newest chunk is dropped rather than the oldest, unlike the
        # conference backlog (`_conference_backlog.TrackBacklog`), for two
        # reasons: control items ("eor", the teardown sentinel) share this
        # queue and transports rely on them to settle playback state, so
        # evicting from the head could silently swallow one; and for a
        # contiguous utterance, truncating the tail is kinder than punching a
        # gap in the middle. A queue this far behind belongs to a client that
        # is about to be disconnected anyway — the bound is here to stop the
        # growth, not to preserve fidelity for a socket nobody is reading.
        if queue.qsize() >= _MAX_QUEUED_AUDIO_CHUNKS:
            dropped = self._audio_dropped.get(session.id, 0) + 1
            self._audio_dropped[session.id] = dropped
            if dropped % _DROP_LOG_INTERVAL == 1:
                logger.warning(
                    "Outbound audio backlog full for session %s (%d chunks queued) — "
                    "dropping; total dropped %d. The transport is not draining.",
                    session.id,
                    queue.qsize(),
                    dropped,
                )
            return

        queue.put_nowait(("audio", audio, resamplers, transport_rate, gen))
        # A full-duplex model sends silence between its words.
        if not self._provider.full_duplex or pcm16_has_activity(audio):
            self._endings.said(session.id, len(audio) / 2 / self._output_sample_rate)
        if spawn_worker:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                with self._state_lock:
                    self._audio_send_queues.pop(session.id, None)
                return
            self._audio_send_workers[session.id] = self._track_task(
                loop,
                self._audio_send_worker(session, queue),
                name=f"rt_send_audio:{session.id}",
            )

    async def _audio_send_worker(self, session: VoiceSession, queue: asyncio.Queue[Any]) -> None:
        """Resident consumer: drains the session's outbound queue in order.

        Audio chunks and the end-of-response flush travel through the same
        queue, so audio -> flush -> RESPONSE_END ordering is structural —
        it no longer depends on task-creation FIFO surviving awaits in the
        transport. Exits on the ``None`` sentinel enqueued at session
        teardown. Stale generations are dropped here, before paying the
        resample, so a barge-in flushes queued audio at queue speed.
        """
        while True:
            item = await queue.get()
            if item is None:
                return
            try:
                if item[0] == "audio":
                    _, audio, resamplers, transport_rate, gen = item
                    with self._state_lock:
                        if self._audio_generation.get(session.id, 0) != gen:
                            continue
                    await self._process_provider_audio(
                        session, audio, resamplers, transport_rate, gen
                    )
                else:  # "eor" — end-of-response flush + signal
                    _, resamplers, transport_rate, gen, response_gen = item
                    await self._flush_and_signal_end(
                        session, resamplers, transport_rate, gen, response_gen
                    )
            except Exception:
                logger.exception("Error sending provider audio for session %s", session.id)

    async def _process_provider_audio(
        self,
        session: VoiceSession,
        audio: bytes,
        resamplers: tuple[Any, Any] | None,
        transport_rate: int | None,
        gen: int,
    ) -> None:
        """Resample (off-loop), run pipeline/taps/recording, send to transport."""
        if resamplers and transport_rate and transport_rate != self._output_sample_rate:
            from roomkit.voice.audio_frame import AudioFrame as _AudioFrame

            frame = _AudioFrame(
                data=audio,
                sample_rate=self._output_sample_rate,
                channels=1,
                sample_width=2,
            )
            frame = await self._resample_off_loop(
                resamplers[1], frame, transport_rate, direction="outbound", stream=session.id
            )
            audio = bytes(frame.data)
        if not audio:
            return

        # Route through pipeline outbound path for AEC reference feeding,
        # recorder taps, and post-processors.
        if self._pipeline is not None:
            from roomkit.voice.audio_frame import AudioFrame as _AudioFrame

            rate = transport_rate or self._output_sample_rate
            out_frame = _AudioFrame(data=audio, sample_rate=rate, channels=1, sample_width=2)
            out_frame = self._pipeline.process_outbound(session, out_frame)
            audio = out_frame.data

        # Fire outbound audio taps (e.g. avatar lip-sync)
        rate = transport_rate or self._output_sample_rate
        for cb in getattr(self, "_outbound_audio_taps", []):
            try:
                cb(session, audio, rate)
            except Exception:
                logger.debug("Outbound audio tap error", exc_info=True)

        # Recording tap: send AI audio to room recorder (non-pipeline path)
        if self._pipeline is None:
            with self._state_lock:
                rec = self._recording_tracks.get(session.id)
            if rec is not None and self._framework is not None:
                audio_track, rec_room_id = rec
                self._framework._room_recorder_mgr.on_data(
                    rec_room_id,
                    audio_track,
                    audio,
                    time.monotonic() * 1000,
                )

        await self._send_outbound_audio(session, audio, gen)

    async def _send_outbound_audio(self, session: VoiceSession, audio: bytes, gen: int) -> None:
        """Send audio to transport, skipping if the generation is stale."""
        with self._state_lock:
            current_gen = self._audio_generation.get(session.id, 0)
        if current_gen != gen:
            return

        binding = self._session_bindings.get(session.id)
        if binding is not None and binding.output_muted:
            return

        await self._transport.send_audio(session, audio)
        if not self._transport.supports_playback_callback:
            self._fire_audio_level_task(
                session,
                rms_db(audio),
                HookTrigger.ON_OUTPUT_AUDIO_LEVEL,
            )

    def _on_transport_audio_played(self, session: VoiceSession, audio: AudioFrame | bytes) -> None:
        """Track reported playback and known buffering, then fire its level hook."""
        raw = audio if isinstance(audio, bytes) else audio.data
        playback_ended = not isinstance(audio, bytes) and bool(
            audio.metadata.get("playback_ended")
        )

        with self._state_lock:
            if playback_ended:
                self._playback_started_at.pop(session.id, None)
                self._playback_position_ms.pop(session.id, None)
                self._playback_buffer.pop(session.id, None)
                self._audio_forward_count.pop(session.id, None)
            else:
                played_bytes = (
                    int(
                        audio.metadata.get(
                            "played_bytes",
                            len(raw) if any(raw) else 0,
                        )
                    )
                    if not isinstance(audio, bytes)
                    else (len(raw) if any(raw) else 0)
                )
                if played_bytes > 0:
                    if not isinstance(audio, bytes) and "playback_buffer_ms" in audio.metadata:
                        self._playback_buffer[session.id] = (
                            float(audio.metadata["playback_buffer_ms"]),
                            time.monotonic(),
                        )
                    self._playback_started_at.setdefault(session.id, time.monotonic())
                    if not isinstance(audio, bytes):
                        bytes_per_ms = (
                            audio.sample_rate * audio.channels * audio.sample_width / 1000
                        )
                        if bytes_per_ms > 0:
                            self._playback_position_ms[session.id] = (
                                self._playback_position_ms.get(session.id, 0.0)
                                + played_bytes / bytes_per_ms
                            )

        self._fire_audio_level_task(session, rms_db(raw), HookTrigger.ON_OUTPUT_AUDIO_LEVEL)
