"""What the audio pipeline reports about itself.

Instrumentation only — spans, per-stage timings, frame and byte counters.  It
is kept apart from :mod:`roomkit.voice.pipeline.engine` because none of it
touches the audio: the engine calls in, the audio never depends on the answer.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from threading import Lock
from typing import TYPE_CHECKING, Any

from roomkit.telemetry.base import Attr, SpanKind
from roomkit.voice.base import VoiceCapability

if TYPE_CHECKING:
    from roomkit.telemetry.base import TelemetryProvider
    from roomkit.voice.pipeline.config import AudioPipelineConfig

logger = logging.getLogger(__name__)

_METRIC_INTERVAL_FRAMES = 500
"""How many frames one stream processes between two metric emissions."""


def active_stage_names(
    config: AudioPipelineConfig,
    *,
    resampling: bool,
    backend_capabilities: VoiceCapability,
) -> str:
    """Name the inbound stages that will actually run, in pipeline order.

    Reported once per speech segment as ``pipeline.stages``, so a trace shows
    what the audio went through rather than what was configured — AEC and AGC
    are configured but skipped when the backend cancels and levels natively.
    """
    native_aec = VoiceCapability.NATIVE_AEC in backend_capabilities
    native_agc = VoiceCapability.NATIVE_AGC in backend_capabilities
    stages = (
        ("resampler", resampling),
        ("dtmf", config.dtmf is not None),
        ("aec", config.aec is not None and not native_aec),
        (
            "agc",
            (config.agc is not None or config.agc_config is not None) and not native_agc,
        ),
        ("denoiser", config.denoiser is not None),
        ("vad", config.vad is not None),
        ("diarization", config.diarization is not None),
    )
    return ",".join(name for name, runs in stages if runs)


@dataclass(slots=True)
class _Segment:
    span: str
    frames: int = 0
    timings: dict[str, int] = field(default_factory=dict)

    def add_time(self, stage: str, elapsed_ns: int) -> None:
        self.timings[stage] = self.timings.get(stage, 0) + elapsed_ns


class _PipelineTelemetry:
    """Spans and counters for one :class:`AudioPipeline`.

    Every method is a cheap no-op when no provider is configured — the engine
    calls these on the media path, once or more per frame, and an unobserved
    pipeline must not pay for the observation it isn't making.

    State is keyed by stream, like the stages themselves: :meth:`release` frees
    one stream's worth when its track goes away.
    """

    def __init__(
        self,
        provider: TelemetryProvider | None,
        stages: str,
    ) -> None:
        self._provider = provider
        self._stages = stages
        # Never invoke a provider under the lock. It may reenter the pipeline.
        self._lock = Lock()
        self.generation = 0
        self._closed = False
        self._segments: dict[str, _Segment] = {}
        # Span the segments hang under (stream -> VOICE_SESSION span_id)
        self._parent_spans: dict[str, str] = {}
        self._frames: dict[str, int] = {}
        self._bytes: dict[str, int] = {}

    def set_parent_span(self, stream: str, span_id: str) -> None:
        """Set the parent span (VOICE_SESSION) that segment spans hang under."""
        self._parent_spans[stream] = span_id

    def in_segment(self, stream: str) -> bool:
        """Whether a speech segment is open for this stream."""
        return stream in self._segments

    def segment(self, stream: str, generation: int) -> _Segment | None:
        """Keep stage timings attached to the segment that began the work."""
        segment = self._segments.get(stream)
        return segment if generation == self.generation else None

    def start_segment(self, stream: str, generation: int) -> None:
        """Open a segment unless the frame belongs to a previous pipeline lifetime."""
        if self._provider is None or self._closed or generation != self.generation:
            return
        span = self._provider.start_span(
            SpanKind.PIPELINE_SPEECH_SEGMENT,
            "pipeline.speech_segment",
            parent_id=self._parent_spans.get(stream),
            session_id=stream,
            attributes={Attr.PIPELINE_STAGES: self._stages},
        )
        previous = None
        with self._lock:
            stale = self._closed or generation != self.generation
            if not stale:
                previous = self._segments.get(stream)
                self._segments[stream] = _Segment(span)
        if stale:
            self._cancel(span)
        elif previous is not None:
            self._finish(previous)

    def end_segment(self, stream: str, generation: int) -> None:
        """A late speech end must not close a newer segment after reset."""
        if self._provider is None:
            return
        with self._lock:
            if generation != self.generation:
                return
            segment = self._segments.pop(stream, None)
        if segment is not None:
            self._finish(segment)

    def _finish(self, segment: _Segment) -> None:
        if self._provider is None:
            return
        attributes: dict[str, Any] = {Attr.PIPELINE_FRAMES: segment.frames}
        for stage, ns in segment.timings.copy().items():
            attributes[f"pipeline.{stage}_ms"] = round(ns / 1_000_000, 2)
        self._provider.end_span(segment.span, attributes=attributes)

    def count_frame(self, stream: str, generation: int) -> None:
        """Count one frame against the open segment."""
        if (segment := self.segment(stream, generation)) is not None:
            segment.frames += 1

    def record_frame(self, stream: str, size: int, generation: int) -> None:
        """Count processed frames per stream, ignoring frames from before a reset."""
        if self._provider is None:
            return
        with self._lock:
            if generation != self.generation or self._closed:
                return
            frames = self._frames.get(stream, 0) + 1
            self._frames[stream] = frames
            total_bytes = self._bytes.get(stream, 0) + size
            self._bytes[stream] = total_bytes
        if frames % _METRIC_INTERVAL_FRAMES != 0:
            return
        self._provider.record_metric(
            "roomkit.pipeline.frame_count",
            float(frames),
            attributes={"session_id": stream},
        )
        self._provider.record_metric(
            "roomkit.pipeline.bytes_processed",
            float(total_bytes),
            unit="bytes",
            attributes={"session_id": stream},
        )

    def release(self, stream: str) -> None:
        """Finish one stream normally, keeping other streams active."""
        with self._lock:
            segment = self._segments.pop(stream, None)
            self._parent_spans.pop(stream, None)
            self._frames.pop(stream, None)
            self._bytes.pop(stream, None)
        if segment is not None:
            self._finish(segment)

    def clear(self, *, closing: bool = False) -> None:
        """Cancel unfinished segments without reporting partial frame counts or timings."""
        with self._lock:
            self._closed |= closing
            self.generation += 1
            pending, self._segments = self._segments, {}
            self._parent_spans.clear()
            self._frames.clear()
            self._bytes.clear()
        for segment in pending.values():
            self._cancel(segment.span)

    def _cancel(self, span: str) -> None:
        if self._provider is not None:
            try:
                self._provider.end_span(span, status="cancelled")
            except Exception:
                logger.exception("Failed to cancel a speech segment during pipeline teardown")
