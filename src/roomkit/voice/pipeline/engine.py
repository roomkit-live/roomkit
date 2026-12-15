"""Audio pipeline engine — frame processing orchestrator."""

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import inspect
import itertools
import logging
import threading
import time
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any

from roomkit.core.task_utils import close_unstarted, log_task_exception
from roomkit.voice.base import VoiceCapability, speaker_label
from roomkit.voice.pipeline._aec_activity import EchoActivity
from roomkit.voice.pipeline._ended_streams import EndedStreams
from roomkit.voice.pipeline._recording_sessions import RecordingSessions, SessionRecording
from roomkit.voice.pipeline._stream_stages import StageLock
from roomkit.voice.pipeline._telemetry import _PipelineTelemetry, _Segment, active_stage_names
from roomkit.voice.pipeline.resampler.linear import LinearResamplerProvider
from roomkit.voice.pipeline.resampler.sinc import SincResamplerProvider
from roomkit.voice.pipeline.vad.base import VADEventType

if TYPE_CHECKING:
    from collections.abc import Awaitable
    from types import TracebackType

    from roomkit.voice.audio_frame import AudioFrame
    from roomkit.voice.base import VoiceSession
    from roomkit.voice.pipeline._ended_streams import SessionCapture
    from roomkit.voice.pipeline.config import AudioPipelineConfig
    from roomkit.voice.pipeline.debug_taps import DebugTapSession
    from roomkit.voice.pipeline.diarization.base import DiarizationResult
    from roomkit.voice.pipeline.dtmf.base import DTMFEvent
    from roomkit.voice.pipeline.recorder.base import RecordingHandle, RecordingResult
    from roomkit.voice.pipeline.resampler.base import ResamplerProvider
    from roomkit.voice.pipeline.vad.base import VADEvent

logger = logging.getLogger("roomkit.voice.pipeline")


def _maybe_schedule(
    result: object, home_loop: asyncio.AbstractEventLoop | None = None
) -> asyncio.Task[Any] | concurrent.futures.Future[Any] | None:
    """Schedule a coroutine if the callback returned one; what runs it, or
    ``None`` when nothing does.

    A frame chain running off the loop sends its callbacks home first
    (:meth:`AudioPipeline._fanout`), so they create their coroutines on the
    loop. A session lifecycle call made from a thread with no running loop
    still invokes its recording callbacks there, and a coroutine created
    on such a thread has no loop to land on, so it is sent to *home_loop*:
    dropping it would silently unplug whoever registered the callback.
    """
    if not asyncio.coroutines.iscoroutine(result):
        return None
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        if home_loop is not None and not home_loop.is_closed():
            future = asyncio.run_coroutine_threadsafe(result, home_loop)
            future.add_done_callback(_log_future_exception)
            return future
        # No loop to send it to — log and close to avoid a "never awaited"
        # warning. Only reachable for a pipeline built outside async context.
        logger.warning("Async callback returned outside event loop; dropping")
        result.close()
        return None
    task = loop.create_task(result)
    task.add_done_callback(log_task_exception)
    return task


async def _await_recording_observer(work: Awaitable[Any]) -> None:
    await work


def _close_unheard(
    publishing: asyncio.Task[Any] | concurrent.futures.Future[Any] | None, pending: list[Any]
) -> None:
    """Close the announcement subscribers' coroutines *publishing* did not
    await, once it ends however it ends (cancelled before its first step,
    or between two of them), or at once when nothing runs it."""
    if publishing is None:
        close_unstarted(*pending)
        return
    publishing.add_done_callback(lambda _done: close_unstarted(*pending))


def _schedule_capture(
    result: object, subject: SessionCapture, home_loop: asyncio.AbstractEventLoop | None
) -> None:
    if not asyncio.coroutines.iscoroutine(result):
        return

    started = False

    async def deliver() -> None:
        nonlocal started
        if not subject.ended.is_set():
            started = True
            await result

    def close_pending(_done: object = None) -> None:
        if not started:
            result.close()

    job = deliver()
    try:
        scheduled = _maybe_schedule(job, home_loop)
    except RuntimeError:
        job.close()
        close_pending()
        raise
    if scheduled is None:
        close_pending()
    else:
        scheduled.add_done_callback(close_pending)


def _log_future_exception(future: concurrent.futures.Future[Any]) -> None:
    """`log_task_exception`'s twin for ``run_coroutine_threadsafe`` futures."""
    if future.cancelled():
        return
    exc = future.exception()
    if exc is not None:
        logger.error("Unhandled exception in pipeline callback", exc_info=exc)


# Callback type aliases
SpeechEndPipelineCallback = Callable[["VoiceSession", bytes], Any]
SpeechFramePipelineCallback = Callable[["VoiceSession", "AudioFrame"], Any]
ProcessedFrameCallback = Callable[["VoiceSession", "AudioFrame"], Any]
VADEventCallback = Callable[["VoiceSession", "VADEvent"], Any]
SpeakerChangeCallback = Callable[["VoiceSession", "DiarizationResult"], Any]
DTMFCallback = Callable[["VoiceSession", "DTMFEvent"], Any]
RecordingStartedCallback = Callable[["VoiceSession", "RecordingHandle"], Any]
RecordingStoppedCallback = Callable[["VoiceSession", "RecordingResult"], Any]


class _StageEnvelope:
    """What one inbound stage runs inside: a failure it survives, and a clock.

    The pipeline runs on the media path and there is no caller to unwind to, so
    a stage that raises is logged and the frame carries on as the previous stage
    left it — the assignment inside the block simply never happens.  Its time
    still counts: a stage that fails slowly is worth seeing.

    Only a frame inside a speech segment is timed, because that segment's span
    is where the timings are reported and there is nowhere else to put them.

    This is deliberately a plain object rather than a ``@contextmanager``
    generator, which measured 2.3x its cost per stage for the same call site.
    """

    __slots__ = ("_segment", "_stage", "_started")

    def __init__(self, segment: _Segment | None, stage: str) -> None:
        self._segment = segment
        self._stage = stage
        self._started = time.perf_counter_ns() if segment is not None else 0

    def __enter__(self) -> None:
        return None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool:
        if self._segment is not None:
            self._segment.add_time(self._stage, time.perf_counter_ns() - self._started)
        if exc is None:
            return False
        logger.error("Pipeline stage '%s' error", self._stage, exc_info=exc)
        return isinstance(exc, Exception)


@dataclass
class InboundResult:
    """What the inbound stages produced for one frame.

    Returned by :meth:`AudioPipeline.process_inbound_stream`, the pull-style
    entry point.  A caller that owns its own lane reads the result rather than
    registering callbacks, because the callback contract is written in terms of
    a VoiceSession and a lane has none.
    """

    frame: AudioFrame
    """The frame as the last stage left it."""

    vad_event: VADEvent | None
    """What the VAD said about this frame, if a VAD is configured."""


class AudioPipeline:
    """Orchestrates audio frame processing through pipeline stages.

    Inbound processing order:
        [Resampler] -> [Recorder tap] -> [DTMF] -> [AEC] -> [AGC] ->
        [Denoiser] -> [VAD] -> [Diarization]

    Outbound processing order:
        [PostProcessors] -> [Recorder tap] -> AEC.feed_reference -> [Resampler]

    AEC and AGC stages are skipped when the backend declares
    NATIVE_AEC / NATIVE_AGC capabilities.
    """

    def __init__(
        self,
        config: AudioPipelineConfig,
        *,
        backend_capabilities: VoiceCapability = VoiceCapability.NONE,
        backend_feeds_aec_reference: bool = False,
    ) -> None:
        self._config = config
        # The loop this pipeline calls home, captured at construction (the
        # channel builds its pipeline inside async context). A frame chain
        # running off the loop sends its callbacks here (_fanout), and a
        # coroutine created off-loop is sent here by _maybe_schedule.
        try:
            self._home_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            self._home_loop = None
        self._agc = config.agc
        if self._agc is None and config.agc_config is not None:
            from roomkit.voice.pipeline.agc.simple import SimpleAGCProvider

            self._agc = SimpleAGCProvider(config.agc_config)
        if config.vad_config is not None:
            if config.vad is None:
                logger.warning("vad_config is set without a vad provider; nothing to tune")
            else:
                config.vad.configure(config.vad_config)
        self._backend_capabilities = backend_capabilities
        self._backend_feeds_aec_ref = backend_feeds_aec_reference
        self._speech_end_callbacks: list[SpeechEndPipelineCallback] = []
        self._speech_frame_callbacks: list[SpeechFramePipelineCallback] = []
        self._processed_frame_callbacks: list[ProcessedFrameCallback] = []
        self._vad_event_callbacks: list[VADEventCallback] = []
        self._in_speech_sessions: set[str] = set()
        # Streams handed to the stages — the keys reset() must release.
        self._stage_streams: set[str] = set()
        self._stage_locks: weakref.WeakValueDictionary[str, StageLock] = (
            weakref.WeakValueDictionary()
        )
        self._diarizer_locks: weakref.WeakValueDictionary[str, StageLock] = (
            weakref.WeakValueDictionary()
        )
        self._stage_registry_lock = threading.Lock()
        self._ended_streams = EndedStreams()
        self._speaker_change_callbacks: list[SpeakerChangeCallback] = []
        self._dtmf_callbacks: list[DTMFCallback] = []
        self._recording_started_callbacks: list[RecordingStartedCallback] = []
        self._recording_stopped_callbacks: list[RecordingStoppedCallback] = []
        self._speaker_lock = threading.Lock()
        self._last_speaker_id: dict[str, str | None] = {}
        # Format that actually reaches AEC after inbound normalization, keyed
        # by stream. A channel can carry sessions with different native
        # formats, and the pre-resampler transport format is not what AEC sees.
        self._aec_capture_formats: dict[str, tuple[int, int, int]] = {}
        self._aec_capture_formats_lock = threading.Lock()
        # A stream may have more than one concurrent playback source (for
        # example TTS layered onto a human-to-human bridge).  Keep the AEC
        # active until the last source stops; resetting it when only TTS ends
        # would destroy the bridge's still-live adaptive filter.
        self._echo_activity = EchoActivity()
        self._playback_markers: dict[str, tuple[int, int]] = {}
        # Lazy resampler for AEC reference (created on first mismatch)
        self._aec_resampler: ResamplerProvider | None = None
        self._aec_resampler_lock = threading.Lock()
        self._recordings = RecordingSessions()
        self._recording_handles = self._recordings.admitted
        self._recording_finalized: RecordingStoppedCallback | None = None
        # Per-session lock for process_outbound — serializes concurrent
        # outbound calls (bridge forwarding + TTS) for the same target
        # session to protect the recorder handle and other per-session state.
        self._outbound_locks: dict[str, threading.Lock] = {}
        # Debug tap sessions (per session, keyed by session_id)
        self._debug_tap_sessions: dict[str, DebugTapSession] = {}
        # Whether playback-time AEC reference is wired (suppresses
        # generation-time feeding in process_outbound).
        self._playback_aec_wired = False
        # Separate resampler for playback AEC path (may run on audio thread)
        self._playback_aec_resampler: ResamplerProvider | None = None
        self._playback_aec_resampler_lock = threading.Lock()
        # Resolve effective resampler (auto-default when contract is set)
        self._resampler: ResamplerProvider | None
        if config.resampler is not None:
            self._resampler = config.resampler
        elif config.contract is not None:
            self._resampler = _create_default_resampler()
        else:
            self._resampler = None
        # The default keeps a stream's last millisecond or two for its next
        # frame: outbound gets an instance of its own. A resampler the
        # integrator configured serves both directions.
        self._outbound_resampler = (
            _create_default_resampler(warn=False)
            if config.resampler is None and config.contract is not None
            else self._resampler
        )
        # Outbound, a resampler stream is one producer's signal, not one
        # session's: two replies, or a reply and the bridge's audio, may
        # reach a session at once, and a stream's history must follow one of
        # them. No key is its own session's id, inbound's key, so a
        # resampler serving both directions keeps a session's two directions
        # apart (see _outbound_stream). The keys a session's audio was
        # converted under, by session, for their release.
        self._outbound_streams: dict[str, set[str]] = {}
        self._outbound_streams_lock = threading.Lock()
        self._replies = itertools.count()
        # Spans, stage timings and counters — instrumentation, no audio.  The
        # stage list is fixed once the config is: nothing here reads it again.
        self._telemetry = _PipelineTelemetry(
            config.telemetry,
            active_stage_names(
                config,
                resampling=self._resampler is not None and config.contract is not None,
                backend_capabilities=backend_capabilities,
            ),
        )

    # -----------------------------------------------------------------
    # Callback registration
    # -----------------------------------------------------------------

    def on_speech_end(self, callback: SpeechEndPipelineCallback) -> None:
        """Register callback for when VAD detects speech end."""
        self._speech_end_callbacks.append(callback)

    def on_speech_frame(self, callback: SpeechFramePipelineCallback) -> None:
        """Register callback for processed audio frames during speech."""
        self._speech_frame_callbacks.append(callback)

    def on_processed_frame(self, callback: ProcessedFrameCallback) -> None:
        """Register callback for every processed inbound frame.

        Fires after all pipeline stages (AEC, denoiser, VAD, etc.) for
        every frame, regardless of speech state.  Used by continuous STT
        streaming when no local VAD is configured.
        """
        self._processed_frame_callbacks.append(callback)

    def _remove_processed_frame(self, callback: ProcessedFrameCallback) -> None:
        self._processed_frame_callbacks.remove(callback)

    def on_vad_event(self, callback: VADEventCallback) -> None:
        """Register callback for all VAD events."""
        self._vad_event_callbacks.append(callback)

    def on_speaker_change(self, callback: SpeakerChangeCallback) -> None:
        """Register callback for speaker change detection."""
        self._speaker_change_callbacks.append(callback)

    def on_dtmf(self, callback: DTMFCallback) -> None:
        """Register callback for DTMF tone detection."""
        self._dtmf_callbacks.append(callback)

    def on_recording_started(self, callback: RecordingStartedCallback) -> None:
        """Observe the session and its recording handle before either audio tap opens.

        An asynchronous callback withholds capture until it finishes successfully.
        """
        self._recording_started_callbacks.append(callback)

    def on_recording_stopped(self, callback: RecordingStoppedCallback) -> None:
        """Receive the session and final result once its start announcement has settled."""
        self._recording_stopped_callbacks.append(callback)

    def inbound_sample_rate(self, transport_rate: int) -> int:
        """Sample rate of the audio this pipeline hands out for a transport rate.

        Speech segments, VAD pre-roll and processed frames leave the pipeline
        after the inbound resampler, so they are at the contract's internal
        rate whenever resampling runs, and at the transport's rate otherwise.
        """
        if self._resampler is not None and self._config.contract is not None:
            return self._config.contract.internal_format.sample_rate
        return transport_rate

    # -----------------------------------------------------------------
    # Telemetry helpers
    # -----------------------------------------------------------------

    def set_parent_span(self, session_id: str, span_id: str) -> None:
        """Set the parent span (VOICE_SESSION) for pipeline spans."""
        self._telemetry.set_parent_span(session_id, span_id)

    # -----------------------------------------------------------------
    # Inbound processing
    # -----------------------------------------------------------------

    def process_frame(self, session: VoiceSession, frame: AudioFrame) -> None:
        """Process a single inbound audio frame through the pipeline.

        Backwards-compatible alias for process_inbound().
        """
        self.process_inbound(session, frame)

    def _debug_tap(self, session_id: str, stage: str, frame: AudioFrame) -> None:
        """Write a frame to the debug tap for the given stage (if active)."""
        dt = self._debug_tap_sessions.get(session_id)
        if dt is not None:
            dt.tap(stage, frame)

    def debug_tap(self, session_id: str, stage: str, frame: AudioFrame) -> None:
        """Write a frame a transport produced to the session's debug tap for
        *stage* (``transport_raw``, ``aec_reference``: a transport's own echo
        cancellation, RFC §12.3.15), when the taps capture that stage."""
        self._debug_tap(session_id, stage, frame)

    def _is_speaker_change(
        self, stream: str, ended: threading.Event, speaker_id: str | None
    ) -> bool:
        """Whether a diarization result names a speaker other than the stream's last.

        A result attributing the audio to nobody (a null or empty
        ``speaker_id``, RFC §12.3.9) is no speaker: it neither fires
        ON_SPEAKER_CHANGE nor resets the last one.
        """
        if speaker_label(speaker_id) is None:
            return False
        with self._speaker_lock:
            if ended.is_set():
                return False
            if speaker_id == self._last_speaker_id.get(stream):
                return False
            self._last_speaker_id[stream] = speaker_id
            return True

    def _fanout(
        self,
        callbacks: Sequence[Callable[..., Any]],
        subject: SessionCapture | None,
        payload: Any,
        label: str,
    ) -> None:
        """Notify every listener on the loop the channels' code lives on.

        ``subject`` is ``None`` for a stream-keyed caller, which reads the
        result rather than being called back: the callbacks are typed on a
        VoiceSession, so there is nothing honest to hand them.

        The listeners are loop code: a channel's handlers feed asyncio queues,
        cancel tasks and look up the running loop, none of which works from
        another thread. A chain running off the loop (an
        ``inbound_dsp_threads`` worker, a backend's capture thread) therefore
        sends the notification home rather than calling from where it is. The
        hops are queued in the order the chain fired them, so the listeners
        see the inline sequence; only the stages stay off the loop.
        """
        if subject is None:
            return
        home = self._home_loop_from_here()
        if home is None:
            self._notify(callbacks, subject, payload, label)
            return
        try:
            home.call_soon_threadsafe(self._notify, callbacks, subject, payload, label)
        except RuntimeError:
            # Closed since the pipeline was built: nobody is left to notify.
            logger.warning("%s callbacks dropped: the pipeline's loop is closed", label)

    def _home_loop_from_here(self) -> asyncio.AbstractEventLoop | None:
        """The loop to send callbacks to, or ``None`` to call them right here.

        Here is right when this thread runs a loop (inline processing), or
        when the pipeline has no home (built outside async context and never
        activated in one): there is nowhere else to go.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return self._home_loop
        return None

    def _notify(
        self,
        callbacks: Sequence[Callable[..., Any]],
        subject: SessionCapture,
        payload: Any,
        label: str,
    ) -> None:
        """Call every listener, letting none of them stop the others.

        One listener raising must not cost the rest their notification, nor
        interrupt the frame that is still being processed — the pipeline runs
        on the media path and there is no caller to unwind to.

        A session whose end has begun has nobody left to hear: a frame still in
        flight when it ended does not reach the channel's handlers.
        """
        for callback in callbacks:
            if subject.ended.is_set():
                return
            try:
                _schedule_capture(callback(subject.session, payload), subject, self._home_loop)
            except Exception:
                logger.exception("%s callback error", label)

    def _timed_stage(self, stream: str, generation: int, stage: str) -> _StageEnvelope:
        """Wrap one inbound stage — see :class:`_StageEnvelope`.

        Every stage wears this envelope, which is why the block under it can be
        the stage itself: the canonical order of §12.3 reads as a list of stages
        rather than as the plumbing around them.
        """
        return _StageEnvelope(self._telemetry.segment(stream, generation), stage)

    def process_inbound(self, session: VoiceSession, frame: AudioFrame) -> None:
        """Process a single inbound audio frame through the pipeline.

        Order: [Resampler] -> [Recorder tap] -> [DTMF] -> [AEC] -> [AGC] ->
               [Denoiser] -> [VAD] -> [Diarization]

        A frame of a session whose end has begun is not processed. One still in
        the stages when its session was released leaves nothing behind.
        """
        subject = self._ended_streams.capture(session)
        if subject is None:
            return
        self._run_inbound(session.id, subject, frame)
        self._release_if_released(session.id)

    def process_inbound_stream(self, stream: str, frame: AudioFrame) -> InboundResult:
        """Process a frame for a stream that has no VoiceSession behind it.

        Same stages in the same order as :meth:`process_inbound` — there is one
        implementation of the ordering and this shares it — but the result is
        returned instead of fanned out to the registered callbacks, which are
        typed on a VoiceSession.

        This is what a conference lane calls.  The alternative is to fabricate
        a VoiceSession per track, which keying the stages on a stream identity
        exists to make unnecessary.

        Args:
            stream: Identity of the audio stream — the key the stages hold
                their state under, and the one ``release_stream`` frees.
            frame: The frame to process.

        Returns:
            The processed frame and the VAD event it produced, if any.
        """
        return self._run_inbound(stream, None, frame)

    def release_stream(self, stream: str) -> None:
        """Release everything a stream held, in the engine and in the stages.

        A lane calls this when its track goes away.  Stage state is keyed by
        stream and some of it is native memory, so a stream that is never
        released leaks for as long as the pipeline lives.
        """
        self._ended_streams.release_capture(stream)
        self._cleanup_session_state(stream)

    def _run_inbound(
        self, stream: str, subject: SessionCapture | None, frame: AudioFrame
    ) -> InboundResult:
        """Run the inbound stages for one frame.

        ``subject`` holds the session for the registered callbacks. It is
        ``None`` for a stream-keyed caller, which pulls the result instead, and
        the callback fanout is skipped rather than handed something that is not
        a session.
        """
        recording = (
            self._recordings.admitted_recording(stream) if self._recording_handles else None
        )
        current_frame = frame
        speaker_lifetime = None
        if self._config.diarization is not None:
            speaker_lifetime = (
                subject.ended if subject else self._ended_streams.lane_lifetime(stream)
            )

        generation = self._telemetry.generation
        if not self._admit_stream(stream) or (subject is not None and subject.ended.is_set()):
            return InboundResult(frame=frame, vad_event=None)

        self._telemetry.count_frame(stream, generation)

        # Stage 0: Inbound resampler (transport → internal format)
        if self._resampler is not None and self._config.contract is not None:
            int_fmt = self._config.contract.internal_format
            current_frame.metadata["original_sample_rate"] = current_frame.sample_rate
            current_frame.metadata["original_channels"] = current_frame.channels
            with self._timed_stage(stream, generation, "resampler"):
                current_frame = self._resampler.resample(
                    current_frame,
                    int_fmt.sample_rate,
                    int_fmt.channels,
                    int_fmt.sample_width,
                    stream,
                )

        # AEC reference and capture MUST share the exact PCM format. Record the
        # post-resampler frame rather than the transport frame that entered the
        # method, and keep it per stream.
        if (
            self._config.aec is not None
            and VoiceCapability.NATIVE_AEC not in self._backend_capabilities
        ):
            capture_format = (
                current_frame.sample_rate,
                current_frame.channels,
                current_frame.sample_width,
            )
            with self._aec_capture_formats_lock:
                self._aec_capture_formats[stream] = capture_format

        # Stage 1: Recorder inbound tap
        if recording is not None and self._recordings.still_admitted(recording):
            from roomkit.voice.pipeline.recorder.base import RecordingMode

            rec_mode = (
                self._config.recording_config.mode
                if self._config.recording_config is not None
                else RecordingMode.BOTH
            )
            if rec_mode != RecordingMode.OUTBOUND_ONLY:
                try:
                    recording.provider.tap_inbound(recording.handle, current_frame)
                except Exception:
                    logger.exception("Recorder inbound tap error")

        # Debug tap: raw (after resampler, before processing)
        self._debug_tap(stream, "raw", current_frame)

        # Stage 1.5: DTMF detection (before AEC/denoiser to preserve tones)
        if self._config.dtmf is not None:
            with self._timed_stage(stream, generation, "dtmf"):
                dtmf_event = self._config.dtmf.process(current_frame, stream)
                if dtmf_event is not None:
                    # RFC §17.6 — frame metadata travels to recorders, debug
                    # taps and logs, so the digit it carries is the redacted
                    # one whenever redaction is configured. The event handed to
                    # ON_DTMF keeps the raw digit (that hook IS the IVR) and
                    # carries the masked form alongside for anything that
                    # stores or logs it.
                    redaction = self._config.dtmf_redaction
                    digit = dtmf_event.digit
                    redacted = redaction.mask(digit) if redaction is not None else digit
                    current_frame.metadata["dtmf"] = {
                        "digit": redacted,
                        "duration_ms": dtmf_event.duration_ms,
                        "redacted": redacted != digit,
                    }
                    self._fanout(self._dtmf_callbacks, subject, dtmf_event, "DTMF")

        # Stage 2: AEC (skip if backend has NATIVE_AEC)
        if (
            self._config.aec is not None
            and VoiceCapability.NATIVE_AEC not in self._backend_capabilities
        ):
            with self._timed_stage(stream, generation, "aec"):
                current_frame = self._config.aec.process(current_frame, stream)
                current_frame.metadata["aec"] = self._config.aec.name

        # Debug tap: post_aec
        self._debug_tap(stream, "post_aec", current_frame)

        # Stage 3: AGC (skip if backend has NATIVE_AGC)
        if self._agc is not None and VoiceCapability.NATIVE_AGC not in self._backend_capabilities:
            with self._timed_stage(stream, generation, "agc"):
                current_frame = self._agc.process(current_frame, stream)
                current_frame.metadata["agc"] = self._agc.name

        # Debug tap: post_agc
        self._debug_tap(stream, "post_agc", current_frame)

        # Stage 4: Denoiser
        if self._config.denoiser is not None:
            with self._timed_stage(stream, generation, "denoiser"):
                current_frame = self._config.denoiser.process(current_frame, stream)
                current_frame.metadata["denoiser"] = self._config.denoiser.name

        # Debug tap: post_denoiser
        self._debug_tap(stream, "post_denoiser", current_frame)

        # Stage 5: VAD
        vad_event: VADEvent | None = None
        if self._config.vad is not None:
            with self._timed_stage(stream, generation, "vad"):
                vad_event = self._config.vad.process(current_frame, stream)

        if vad_event is not None:
            current_frame.metadata["vad"] = {
                "type": vad_event.type,
                "confidence": vad_event.confidence,
            }

            # Track per-stream speech state for speech_frame callbacks
            if vad_event.type == VADEventType.SPEECH_START:
                self._in_speech_sessions.add(stream)
                self._telemetry.start_segment(stream, generation)
            elif vad_event.type == VADEventType.SPEECH_END:
                self._in_speech_sessions.discard(stream)
                self._telemetry.end_segment(stream, generation)

            # Fire VAD event callbacks
            self._fanout(self._vad_event_callbacks, subject, vad_event, "VAD event")

            # Fire speech_end callbacks with accumulated audio
            if vad_event.type == VADEventType.SPEECH_END and vad_event.audio_bytes is not None:
                # Debug tap: post_vad_speech (accumulated speech segment)
                dt = self._debug_tap_sessions.get(stream)
                if dt is not None:
                    dt.tap_vad_speech(
                        vad_event.audio_bytes,
                        sample_rate=current_frame.sample_rate,
                        channels=current_frame.channels,
                        sample_width=current_frame.sample_width,
                    )
                self._fanout(
                    self._speech_end_callbacks, subject, vad_event.audio_bytes, "Speech end"
                )

        # Fire speech_frame callbacks for processed frames during speech.
        # Includes the SPEECH_START frame, excludes the SPEECH_END frame.
        if stream in self._in_speech_sessions:
            self._fanout(self._speech_frame_callbacks, subject, current_frame, "Speech frame")

        # Bridge VAD state into flat metadata keys for diarization.
        # vad_is_speech is True for all frames during speech (including the
        # SPEECH_START frame).  vad_speech_end marks the boundary frame.
        if stream in self._in_speech_sessions:
            current_frame.metadata["vad_is_speech"] = True
        if vad_event is not None and vad_event.type == VADEventType.SPEECH_END:
            current_frame.metadata["vad_speech_end"] = True

        # Stage 6: Diarization
        self._diarize_inbound(stream, subject, current_frame, speaker_lifetime, generation)

        # Fire processed_frame callbacks for every frame (regardless of speech).
        self._fanout(self._processed_frame_callbacks, subject, current_frame, "Processed frame")

        self._telemetry.record_frame(stream, len(frame.data), generation)

        return InboundResult(frame=current_frame, vad_event=vad_event)

    def _diarize_inbound(
        self,
        stream: str,
        subject: SessionCapture | None,
        frame: AudioFrame,
        ended: threading.Event | None,
        generation: int,
    ) -> None:
        provider = self._config.diarization
        if provider is None or ended is None:
            return
        with self._stream_lock(stream, self._diarizer_locks) as gate:
            if ended.is_set() or gate.resetting_here():
                return
            with self._timed_stage(stream, generation, "diarization"):
                result = provider.process(frame, stream)
            if result is None:
                return
            frame.metadata["diarization"] = {
                "speaker_id": result.speaker_id,
                "confidence": result.confidence,
            }
            changed = self._is_speaker_change(stream, ended, result.speaker_id)
        if changed:
            self._fanout(self._speaker_change_callbacks, subject, result, "Speaker change")

    # -----------------------------------------------------------------
    # Outbound processing
    # -----------------------------------------------------------------

    def process_outbound(self, session: VoiceSession, frame: AudioFrame) -> AudioFrame:
        """Process a single outbound audio frame through the pipeline.

        Thread-safe per session: concurrent calls for the same session
        (e.g. bridge forwarding + TTS) are serialized via a per-session
        lock to protect the recorder handle and other per-session state.

        Order: [PostProcessors] -> [Recorder tap] -> AEC.feed_reference ->
               [Resampler]
        """
        return self._process_outbound(session, frame, _outbound_stream(session.id, "out"))

    def _process_outbound(
        self,
        session: VoiceSession,
        frame: AudioFrame,
        stream: str,
        *,
        channel_output: bool = False,
    ) -> AudioFrame:
        """:meth:`process_outbound`, the resampler keeping *stream*'s state.

        *stream* is one producer's audio to the session: a reply
        (:meth:`_open_outbound`), the bridge's (:meth:`_bridge_stream`), or
        what :meth:`process_outbound` is handed. The other stages see the
        session: they model what it plays.
        """
        if self._stage_lock(session.id).resetting_here():
            return frame
        recording = (
            self._recordings.admitted_recording(session.id) if self._recording_handles else None
        )
        lock = self._outbound_locks.get(session.id)
        if lock is not None:
            lock.acquire()
        try:
            processed = self._process_outbound_unlocked(
                session, frame, stream, recording, channel_output=channel_output
            )
        finally:
            if lock is not None:
                lock.release()
        # Audio still played to a session that has ended is processed for
        # whoever sends it, and leaves no stage state behind.
        self._release_if_released(session.id)
        return processed

    def _open_outbound(self, session_id: str) -> str:
        """A new reply's stream to *session_id*, for :meth:`_process_outbound`."""
        return _outbound_stream(session_id, f"reply-{next(self._replies)}")

    def _bridge_stream(self, session_id: str) -> str:
        """The stream of the audio the bridge forwards to *session_id*."""
        return _outbound_stream(session_id, "bridge")

    def _end_outbound(self, session_id: str, stream: str | None = None) -> None:
        """Drop what the outbound resampler keeps of one producer's audio to a session.

        *stream* is a reply's or the bridge's (``None``: what
        :meth:`process_outbound` converts). Its kernel holds the stream's
        last millisecond or two for the next frame, and the next reply does
        not continue this one: it would open with the end of this reply, a
        click when a barge-in cut it. The dropped end is the reply's last
        millisecond or two, its trailing silence when the reply ran to its
        end. No other stream is touched, inbound's included when the
        resampler is one the integrator configured for both directions.
        """
        if stream is None:
            stream = _outbound_stream(session_id, "out")
        with self._outbound_streams_lock:
            held = self._outbound_streams.get(session_id)
            if held is not None:
                held.discard(stream)
                if not held:
                    del self._outbound_streams[session_id]
        resampler = self._outbound_resampler
        if resampler is None:
            return
        lock = self._outbound_locks.get(session_id)
        if lock is not None:
            lock.acquire()
        try:
            resampler.reset(stream)
        finally:
            if lock is not None:
                lock.release()

    def _postprocess(
        self, frame: AudioFrame, session_id: str, *, require_pcm16: bool
    ) -> AudioFrame:
        for stage in self._config.postprocessors:
            try:
                # A processor may edit its input in place. Keep the last valid frame for playback.
                source = (
                    replace(frame, metadata=copy.deepcopy(frame.metadata))
                    if require_pcm16
                    else frame
                )
                candidate = stage.process(source, session_id)
                if require_pcm16 and candidate.sample_width != 2:
                    logger.warning(
                        "PostProcessor '%s' returned sample_width=%s without a transport "
                        "converter; keeping the previous PCM16 frame",
                        stage.name,
                        candidate.sample_width,
                    )
                    continue
                frame = candidate
            except Exception:
                logger.exception("PostProcessor '%s' error", stage.name)
        return frame

    def _process_outbound_unlocked(
        self,
        session: VoiceSession,
        frame: AudioFrame,
        stream: str,
        recording: SessionRecording | None,
        *,
        channel_output: bool,
    ) -> AudioFrame:
        """Internal outbound processing (caller holds per-session lock)."""
        current_frame = frame
        if session.id not in self._ended_streams and not self._admit_stream(session.id):
            return frame

        # Debug tap: outbound_raw (before postprocessors)
        self._debug_tap(session.id, "outbound_raw", current_frame)

        # Stage 1: PostProcessors
        current_frame = self._postprocess(
            current_frame,
            session.id,
            require_pcm16=channel_output and self._config.contract is None,
        )

        # Debug tap: outbound_final (after postprocessors)
        self._debug_tap(session.id, "outbound_final", current_frame)

        if channel_output:
            # A channel admits only transport-ready frames. Keep the original
            # samples for both taps even when a converter mutates its input.
            converted = current_frame
            if self._outbound_resampler is not None and self._config.contract is not None:
                candidate = replace(current_frame, metadata=copy.deepcopy(current_frame.metadata))
                converted = self._convert_outbound(session, candidate, stream)
            if converted.sample_width != 2:
                raise ValueError(
                    f"VoiceChannel requires PCM16, got sample_width={converted.sample_width}"
                )
            self._tap_outbound(session, current_frame, recording)
            return converted

        self._tap_outbound(session, current_frame, recording)
        return self._convert_outbound(session, current_frame, stream)

    def _tap_outbound(
        self, session: VoiceSession, frame: AudioFrame, recording: SessionRecording | None
    ) -> None:
        if recording is not None and self._recordings.still_admitted(recording):
            from roomkit.voice.pipeline.recorder.base import RecordingMode

            rec_mode = (
                self._config.recording_config.mode
                if self._config.recording_config is not None
                else RecordingMode.BOTH
            )
            if rec_mode != RecordingMode.INBOUND_ONLY:
                try:
                    recording.provider.tap_outbound(recording.handle, frame)
                except Exception:
                    logger.exception("Recorder outbound tap error")

        self._feed_generated_reference(frame, session.id)

    def _convert_outbound(
        self, session: VoiceSession, current_frame: AudioFrame, stream: str
    ) -> AudioFrame:
        if self._outbound_resampler is not None and self._config.contract is not None:
            out_fmt = self._config.contract.transport_outbound_format
            with self._outbound_streams_lock:
                streams = self._outbound_streams.setdefault(session.id, set())
                first_frame = stream not in streams
                streams.add(stream)
            try:
                if first_frame:
                    self._outbound_resampler.reset(stream)
                current_frame = self._outbound_resampler.resample(
                    current_frame,
                    out_fmt.sample_rate,
                    out_fmt.channels,
                    out_fmt.sample_width,
                    stream,
                )
            except Exception:
                logger.exception("Outbound resampler error")

        return current_frame

    def _feed_generated_reference(self, frame: AudioFrame, stream: str) -> None:
        """Feed the AEC the audio as it is generated, when nothing feeds it at playback.

        Skipped when the backend feeds reference at the transport level
        (time-aligned with actual speaker output), when the backend has
        NATIVE_AEC, when playback-time feeding is wired via
        feed_aec_reference(), or when the stream's session has ended (no
        capture is left to cancel). The reference must match the inbound
        sample rate — resampled if the outbound frame is at a different rate.
        """
        if (
            self._config.aec is None
            or VoiceCapability.NATIVE_AEC in self._backend_capabilities
            or self._backend_feeds_aec_ref
            or self._playback_aec_wired
            or stream in self._ended_streams
        ):
            return
        try:
            ref_frame = self._normalize_aec_reference(frame, stream, playback=False)
            self._config.aec.feed_reference(ref_frame, stream)
        except Exception:
            logger.exception("AEC feed_reference error")

    # -----------------------------------------------------------------
    # External AEC reference (playback-time aligned)
    # -----------------------------------------------------------------

    def enable_playback_aec_feed(self) -> None:
        """Mark that AEC reference is fed at playback time.

        When called, ``process_outbound()`` skips its own
        ``aec.feed_reference()`` to avoid double-feeding with
        misaligned timing.
        """
        self._playback_aec_wired = True

    def feed_aec_reference(self, frame: AudioFrame, stream: str) -> None:
        """Feed an AEC reference frame directly (from speaker output).

        Called by the backend's speaker callback at playback time so
        the AEC has time-aligned reference for echo cancellation.

        Args:
            frame: The audio frame the speaker is playing.
            stream: Identity of the stream this playback belongs to — the
                session whose canceller should model this echo.

        Thread-safety: may be called from the audio I/O thread.  Uses
        a separate resampler instance from ``process_outbound`` to
        avoid thread-safety issues.
        """
        if (
            self._config.aec is None
            or VoiceCapability.NATIVE_AEC in self._backend_capabilities
            or self._backend_feeds_aec_ref
            or stream in self._ended_streams
        ):
            return
        try:
            with self._stage_lock(stream):
                if stream in self._ended_streams:
                    return
                if not self._admit_stream(stream) or stream in self._ended_streams:
                    return
                ref_frame = self._normalize_aec_reference(frame, stream, playback=True)
                self._config.aec.feed_reference(ref_frame, stream)
        except Exception:
            logger.exception("AEC feed_reference error (playback)")

    def _normalize_aec_reference(
        self,
        frame: AudioFrame,
        stream: str,
        *,
        playback: bool,
    ) -> AudioFrame:
        """Convert a reference to the exact PCM format AEC sees on capture."""
        with self._aec_capture_formats_lock:
            target = self._aec_capture_formats.get(stream)
        if target is None and self._config.contract is not None:
            internal = self._config.contract.internal_format
            target = (internal.sample_rate, internal.channels, internal.sample_width)
        if target is None:
            return frame

        target_rate, target_channels, target_width = target
        if (
            frame.sample_rate == target_rate
            and frame.channels == target_channels
            and frame.sample_width == target_width
        ):
            return frame

        lock = self._playback_aec_resampler_lock if playback else self._aec_resampler_lock
        with lock:
            if playback:
                if self._playback_aec_resampler is None:
                    self._playback_aec_resampler = _create_default_resampler()
                resampler = self._playback_aec_resampler
            else:
                if self._aec_resampler is None:
                    self._aec_resampler = _create_default_resampler()
                resampler = self._aec_resampler
            return resampler.resample(
                frame,
                target_rate,
                target_channels,
                target_width,
                stream,
            )

    @property
    def runs_aec(self) -> bool:
        """Whether this pipeline cancels echo itself (an AEC the backend does not replace)."""
        return (
            self._config.aec is not None
            and VoiceCapability.NATIVE_AEC not in self._backend_capabilities
        )

    def _begin_aec_playback(self, stream: str, playback: object) -> None:
        if not self.runs_aec:
            return
        with self._stage_lock(stream):
            _, outstanding = self._playback_markers.get(stream, (0, 0))
            self._playback_markers[stream] = (id(playback), outstanding + 1)
            self.set_aec_active(stream, True)

    def _finish_aec_marker(self, stream: str, reference_continues: bool) -> None:
        with self._stage_lock(stream):
            if stream in self._playback_markers:
                owner, outstanding = self._playback_markers[stream]
                outstanding = max(0, outstanding - 1)
                self._playback_markers[stream] = (owner, outstanding)
                if outstanding:
                    return
            if not reference_continues:
                self.set_aec_active(stream, False)

    def _finish_aec_tail(self, stream: str, playback: object) -> None:
        # The timer holds playback until it returns, keeping its identity unique.
        with self._stage_lock(stream):
            marker = self._playback_markers.get(stream)
            if marker is not None and marker[0] == id(playback):
                self.set_aec_active(stream, False)

    def set_aec_active(
        self,
        stream: str,
        active: bool,
        *,
        source: str = "playback",
    ) -> None:
        """Track one playback source and update per-stream AEC activity.

        Multiple sources can play into the same session concurrently.  AEC is
        bypassed only after the final source stops.  Its converged adaptive
        filter is preserved for the next playback turn; session teardown owns
        the destructive reset.
        """
        aec = self._config.aec
        if aec is None or not self.runs_aec or stream in self._ended_streams:
            return
        with self._stage_lock(stream):
            if active and not self._admit_stream(stream):
                return
            if stream not in self._ended_streams:
                self._echo_activity.update(aec, stream, source, active)

    # -----------------------------------------------------------------
    # Session lifecycle
    # -----------------------------------------------------------------

    def _cleanup_session_state(self, session_id: str) -> None:
        """Release everything this session held, in the engine and in the stages.

        The stages keep their own per-stream state now, so leaving them alone
        would accumulate one speaker's worth of buffers for every session the
        room ever had.
        """
        self._release_stream_state(session_id)
        self._outbound_locks.pop(session_id, None)
        # A recording still awaiting its announcement is stopped too — that is
        # how a handler refuses during ON_RECORDING_STARTED, and how a session
        # that ends mid-announcement does not leave a recorder open.
        recording = self._recordings.take(session_id)
        if recording is not None:
            try:
                self._recordings.stop(recording)
            except Exception:
                logger.exception("Failed to stop stale recording for %s", session_id)
        dt = self._debug_tap_sessions.pop(session_id, None)
        if dt is not None:
            try:
                dt.close()
            except Exception:
                logger.exception("Failed to close stale debug taps for %s", session_id)

    def _release_stream_state(self, stream: str) -> None:
        """Drop what processing a stream's frames built up, in the engine and the stages.

        The telemetry release closes an open segment span too: a stream may go
        away mid-speech.
        """
        self._release_stage_streams(stream)
        self._in_speech_sessions.discard(stream)
        self._telemetry.release(stream)
        with self._speaker_lock:
            self._last_speaker_id.pop(stream, None)

    def _remember_running_loop(self) -> None:
        """Capture the home loop when an off-loop pipeline first enters asyncio."""
        if self._home_loop is None or self._home_loop.is_closed():
            try:
                self._home_loop = asyncio.get_running_loop()
            except RuntimeError:
                self._home_loop = None

    def on_session_active(self, session: VoiceSession) -> None:
        """Clean up stale session state and start recording if configured."""
        if self._recordings.closed:
            return
        self._remember_running_loop()
        self._ended_streams.forget(session.id)
        with self._stage_lock(session.id):
            self._cleanup_session_state(session.id)
            if session.id in self._ended_streams:
                return
            token = None
            if self._config.recorder is not None and self._config.recording_config is not None:
                token = self._recordings.reserve(session.id)
                if token is None:
                    return
                if session.id in self._ended_streams:
                    self._recordings.attach(session.id, token, None)
                    return
            self._stage_streams.add(session.id)
        self._outbound_locks[session.id] = threading.Lock()

        # Start debug taps if configured. Refused (an output_dir with '..'),
        # the session goes on without them, as it goes on unrecorded.
        if self._config.debug_taps is not None and self._config.debug_taps.output_dir:
            from roomkit.voice.pipeline.debug_taps import DebugTapSession

            try:
                self._debug_tap_sessions[session.id] = DebugTapSession(
                    self._config.debug_taps, session.id
                )
            except ValueError:
                logger.exception("Failed to start debug taps for session %s", session.id)

        if token is not None:
            self._open_recording(session, token)

    def _open_recording(self, session: VoiceSession, token: object) -> None:
        recorder, config = self._config.recorder, self._config.recording_config
        if recorder is None or config is None:
            self._recordings.attach(session.id, token, None)
            return
        if not self._recordings.begin_open(session.id, token, recorder):
            return
        try:
            handle = recorder.start(session, config)
        except Exception:
            self._recordings.attach(session.id, token, None)
            self._recordings.release()
            logger.exception("Failed to start recording for session %s", session.id)
            return
        recording = SessionRecording(session, handle, recorder)
        if self._recordings.attach(session.id, token, recording):
            self._announce_recording(recording)
        else:
            # The session ended or was replaced while the provider opened.
            try:
                self._recordings.stop(recording)
            except Exception:
                logger.exception("Failed to discard a stale recording for %s", session.id)

    def _announce_recording(self, recording: SessionRecording) -> None:
        """Fire ON_RECORDING_STARTED, and publish the handle once it is heard.

        The callbacks are invoked here, synchronously, exactly as they always
        were — a sync subscriber must still be called when the pipeline runs
        off-loop. Only the asynchronous ones are waited for, and only they
        delay capture: a handle sits in the pending slot until they return, so
        no frame reaches the recorder while the announcement is still being
        heard (RFC §17.6). That wait is what makes the hook a consent point
        rather than a notification of capture already under way.
        """
        session, handle = recording.session, recording.handle
        pending: list[Any] = []
        heard = True
        for cb in self._recording_started_callbacks:
            try:
                result = cb(session, handle)
                if inspect.isawaitable(result):
                    pending.append(result)
            except Exception:
                logger.exception("Recording started callback error")
                heard = False

        if not pending:
            self._finish_announcement(recording, heard=heard)
            return
        if self._home_loop is None or self._home_loop.is_closed():
            logger.warning("Recording for %s disabled: no event loop for consent", session.id)
            close_unstarted(*pending)
            self._finish_announcement(recording, heard=False)
            return

        publishing = _maybe_schedule(
            self._publish_after_announcement(recording, pending, heard=heard),
            self._home_loop,
        )
        _close_unheard(publishing, pending)
        if publishing is None:
            self._finish_announcement(recording, heard=False)
        else:
            publishing.add_done_callback(lambda _: self._finish_unheard_announcement(recording))

    def _finish_unheard_announcement(self, recording: SessionRecording) -> None:
        # The runtime can cancel a scheduled coroutine before its first step.
        if not recording.announced.done():
            self._finish_announcement(recording, heard=False)

    async def _publish_after_announcement(
        self, recording: SessionRecording, pending: list[Any], *, heard: bool
    ) -> None:
        """Wait for each subscriber before admitting the session to the recorder."""
        for coro in pending:
            try:
                await coro
            except Exception:
                logger.exception("Recording started callback error")
                heard = False
        self._finish_announcement(recording, heard=heard)

    def _finish_announcement(self, recording: SessionRecording, *, heard: bool) -> None:
        discard = self._recordings.finish_start(recording, heard=heard)
        if discard is None:
            return
        if discard:
            try:
                self._recordings.stop(recording)
            except Exception:
                logger.exception(
                    "Failed to discard unannounced recording for %s", recording.session.id
                )
        recording.announced.set_result(None)

    def _stage_lock(self, stream: str) -> StageLock:
        return self._stream_lock(stream, self._stage_locks)

    def _stream_lock(
        self, stream: str, locks: weakref.WeakValueDictionary[str, StageLock]
    ) -> StageLock:
        with self._stage_registry_lock:
            lock = locks.get(stream)
            if lock is None:
                lock = StageLock()
                locks[stream] = lock
            return lock

    def _admit_stream(self, stream: str) -> bool:
        """Prepare a key once, even when capture and playback arrive together."""
        with self._stage_lock(stream) as stages:
            if stages.resetting_here():
                return False
            if stream not in self._stage_streams:
                self._stage_streams.add(stream)
                stages.reset(lambda: self._reset_frame_stages(stream))
            return stream in self._stage_streams

    def _release_stage_streams(self, session_id: str) -> None:
        stages = self._stage_lock(session_id)
        if stages.resetting_here():
            self._stage_streams.discard(session_id)
        stages.release_or_defer(lambda: self._drop_stages(session_id))

    def _drop_stages(self, session_id: str) -> None:
        self._playback_markers.pop(session_id, None)
        self._release_aec_activity(session_id)
        self._release_outbound_streams(session_id)
        self._stage_lock(session_id).reset(lambda: self._reset_frame_stages(session_id))
        with self._aec_capture_formats_lock:
            self._aec_capture_formats.pop(session_id, None)
        self._stage_streams.discard(session_id)

    def _reset_frame_stages(self, session_id: str) -> None:
        """Drop one stream's state in every stage.

        Stage state is keyed by stream and some of it is native — a
        SpeexEchoState, a DenoiseState, a WebRTC AudioProcessing. Leaving it
        behind when a speaker leaves does not fail a test, it leaks C memory
        for every speaker a long-running room ever had.

        The resamplers are released with the rest: a stateful one holds a
        delay line of the speaker's own audio, so leaving it behind both
        leaks and — if the stream key is ever reused, as a track id can be —
        opens the next stream with the previous one's samples.
        """
        stages = (
            self._resampler,
            self._aec_resampler,
            self._playback_aec_resampler,
            self._config.vad,
            self._config.denoiser,
            self._config.aec if self.runs_aec else None,
            self._agc,
            self._config.dtmf,
            self._config.diarization,
            *self._config.postprocessors,
        )
        for stage in stages:
            if stage is None:
                continue
            if stage is self._config.diarization:
                # Reopening can finish while an old inference is still running.
                # Reset before the next inference on this key can use its cursor.
                gate = self._stream_lock(session_id, self._diarizer_locks)
                gate.release_or_defer(
                    partial(gate.reset, partial(self._reset_stage, stage, session_id)),
                    after_use=True,
                )
            else:
                self._reset_stage(stage, session_id)

    @staticmethod
    def _reset_stage(stage: Any, session_id: str) -> None:
        try:
            stage.reset(session_id)
        except Exception:
            # One stage failing to release must not strand the others.
            logger.exception("Stage '%s' reset error for session %s", stage.name, session_id)

    def _release_outbound_streams(self, session_id: str) -> None:
        """Drop every outbound resampler stream a session's audio left behind:
        a reply whose end never came, the bridge's, ``process_outbound``'s."""
        with self._outbound_streams_lock:
            streams = self._outbound_streams.pop(session_id, set())
        resampler = self._outbound_resampler
        if resampler is None:
            return
        for stream in streams:
            try:
                resampler.reset(stream)
            except Exception:
                logger.exception("Outbound resampler reset error for session %s", session_id)

    def _release_aec_activity(self, session_id: str) -> None:
        """Deactivate AEC when a stream disappears without an explicit stop.

        A transport can end while TTS or a bridge is still marked active.  In
        that path no matching ``set_aec_active(..., False)`` arrives, so the
        lifecycle cleanup must update the provider before dropping bookkeeping.
        This is especially important for legacy providers whose bypass state is
        global: the final departing stream must turn that provider off.
        """
        if self._config.aec is not None and self.runs_aec:
            self._echo_activity.update(self._config.aec, session_id, None, False)

    def on_session_ending(self, session: VoiceSession) -> None:
        """Called when a voice session's end begins, before its teardown awaits.

        From here the session's inbound frames are not processed and the
        callbacks still due for it are dropped. Its state and recording stay
        until :meth:`on_session_ended`, which the channel calls once the
        teardown is done.
        """
        self._ended_streams.mark(session.id, released=False)

    def _release_if_released(self, stream: str) -> None:
        """Release again what work that crossed a stream's release rebuilt for it."""
        if self._ended_streams.released(stream):
            self._release_stream_state(stream)

    def on_session_ended(self, session: VoiceSession) -> None:
        """Called when a voice session ends.

        Marks the session ended (see :meth:`on_session_ending`), releases the
        stages' state for this stream, then stops recording and debug taps if
        active.
        """
        self._ended_streams.mark(session.id, released=True)
        self._release_stream_state(session.id)
        self._outbound_locks.pop(session.id, None)

        # Close debug taps
        dt = self._debug_tap_sessions.pop(session.id, None)
        if dt is not None:
            try:
                dt.close()
            except Exception:
                logger.exception("Failed to close debug taps for %s", session.id)

        if (recording := self._recordings.take(session.id)) is not None:
            self._stop_and_report(recording)

    def _stop_and_report(self, recording: SessionRecording) -> None:
        """Finalize now, even when the start announcement still holds consent."""
        try:
            result = self._recordings.stop(recording)
        except Exception:
            logger.exception("Failed to stop recording for session %s", recording.session.id)
            return
        if self._recording_finalized is not None:
            # Channel hooks retain their binding and apply their own bounded
            # shutdown and framework-event ordering at the instant of finalization.
            self._notify_recording_stopped(self._recording_finalized, recording.session, result)
        session = recording.session
        recording.announced.add_done_callback(
            lambda _: self._report_recording_stopped(session, result)
        )

    def _report_recording_stopped(self, session: VoiceSession, result: RecordingResult) -> None:
        for callback in self._recording_stopped_callbacks:
            self._notify_recording_stopped(callback, session, result)

    def _notify_recording_stopped(
        self, callback: RecordingStoppedCallback, session: VoiceSession, result: RecordingResult
    ) -> None:
        try:
            work = callback(session, result)
            if inspect.isawaitable(work) and not asyncio.iscoroutine(work):
                work = _await_recording_observer(work)
            _maybe_schedule(work, self._home_loop)
        except Exception:
            logger.exception("Recording stopped callback error")

    # -----------------------------------------------------------------
    # Lifecycle
    # -----------------------------------------------------------------

    def reset(self) -> None:
        """Release stream state and report finalized recordings. The pipeline can be reused."""
        recordings = self._recordings.take_all()
        try:
            self._reset_stream_state()
        finally:
            # Stop observers can open a new recording on the same session.
            for recording in recordings:
                self._stop_and_report(recording)

    def _reset_stream_state(self) -> None:
        self._ended_streams.clear_captures()
        self._in_speech_sessions.clear()
        self._telemetry.clear()
        self._outbound_locks.clear()
        with self._aec_capture_formats_lock:
            self._aec_capture_formats.clear()
        failures = self._reset_resamplers()
        with self._outbound_streams_lock:
            self._outbound_streams.clear()
        # Stage state is keyed by stream, so a blanket reset releases every
        # stream the stages were given rather than one anonymous slot.
        for stream in sorted(self._stage_streams | self._echo_activity.streams()):
            self._release_stage_streams(stream)
        with self._speaker_lock:
            self._last_speaker_id.clear()
        # Close debug taps from any previous session
        for session_id, dt in self._debug_tap_sessions.items():
            try:
                dt.close()
            except Exception:
                logger.exception("Failed to close debug taps during reset for %s", session_id)
        self._debug_tap_sessions.clear()
        if len(failures) == 1:
            raise failures[0]
        if failures:
            raise ExceptionGroup("resetting audio resamplers failed", failures)

    def _reset_resamplers(self) -> list[Exception]:
        failures = []
        providers = (self._aec_resampler, self._playback_aec_resampler, self._resampler)
        if self._outbound_resampler is not self._resampler:
            providers += (self._outbound_resampler,)
        for provider in providers:
            if provider is not None:
                try:
                    provider.reset()
                except Exception as exc:
                    failures.append(exc)
        return failures

    def close(self) -> None:
        """Release all pipeline resources.

        Every provider is closed whatever became of the ones before it — the
        providers are independent, and stopping at the first failure left
        every provider after it open for good. What failed is raised together,
        as an ``ExceptionGroup``, once everything has been asked to close.

        Raises:
            ExceptionGroup: if any provider's ``close()`` raised.
        """
        recordings = self._recordings.begin_close(self._config.recorder)
        if recordings is None:
            return
        self._ended_streams.clear_captures()
        self._telemetry.clear(closing=True)
        self._outbound_locks.clear()
        self._echo_activity.clear()
        # Stop active recordings before closing providers, each reported as
        # at its session's end, so ON_RECORDING_STOPPED tells where it was
        # written (RMK-2561).
        for recording in recordings:
            self._stop_and_report(recording)
        failures: list[Exception] = []

        def _close(provider: Any) -> None:
            if provider is None:
                return
            try:
                provider.close()
            except Exception as exc:
                failures.append(exc)
                logger.exception(
                    "Failed to close %s during pipeline close", type(provider).__name__
                )

        # Close debug taps
        for dt in self._debug_tap_sessions.values():
            _close(dt)
        self._debug_tap_sessions.clear()
        _close(self._resampler)
        if self._outbound_resampler is not self._resampler:
            _close(self._outbound_resampler)
        _close(self._aec_resampler)
        _close(self._playback_aec_resampler)
        _close(self._config.vad)
        _close(self._config.denoiser)
        _close(self._config.diarization)
        if self.runs_aec:
            _close(self._config.aec)
        _close(self._agc)
        _close(self._config.dtmf)
        _close(self._recordings)
        for pp in self._config.postprocessors:
            _close(pp)
        _close(self._config.turn_detector)
        _close(self._config.backchannel_detector)
        if failures:
            raise ExceptionGroup(
                f"closing the audio pipeline failed for {len(failures)} provider(s)", failures
            )


def _outbound_stream(session_id: str, producer: str) -> str:
    """The outbound resampler's key for one producer's audio to a session.

    Length-prefixed, as the bridge's pair keys are: a session id is whatever
    a backend made it, and the prefix keeps two sessions' outbound keys
    apart. A key also differs from its own session's id, inbound's key.
    Inbound keys are raw session ids, though: with a resampler configured
    for both directions, a session whose id has this shape (``"3:abc>out"``)
    shares a key with session ``abc``'s outbound stream.
    """
    return f"{len(session_id)}:{session_id}>{producer}"


def _create_default_resampler(*, warn: bool = True) -> ResamplerProvider:
    """Return the windowed sinc with NumPy (RFC 12.3.3), linear interpolation without it.

    *warn* logs the missing NumPy; a pipeline's second instance leaves it to
    the first.

    Without NumPy the sinc's pure-Python path costs 0.2 to 0.8 ms per 20 ms
    frame, on every frame of every stream: linear interpolation is the one
    cheap enough, at the cost of the alias and distortion the RFC warns of.
    """
    try:
        import numpy  # noqa: F401 - only whether it is there
    except ImportError:
        if not warn:
            return LinearResamplerProvider()
        logger.warning(
            "NumPy is not installed: the audio pipeline falls back to the "
            "pure-Python linear resampler, which folds what the target rate "
            "cannot carry back into the band (alias about -3 dB) and costs "
            "~40-200 us per 20 ms frame on every frame of every realtime "
            "session. Install numpy (any roomkit voice extra ships it) for "
            "the windowed-sinc default."
        )
        return LinearResamplerProvider()
    return SincResamplerProvider()
