"""VideoFilterProvider ABC — inspect/replace video frames in the pipeline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from roomkit.video.events import VideoDetectionEvent
from roomkit.video.pipeline.filter._boxes import SeenObjects, seen_objects

if TYPE_CHECKING:
    from collections.abc import Sequence

    from roomkit.video.video_frame import VideoFrame
    from roomkit.video.vision.base import VisionResult


@dataclass
class FilterEvent:
    """An event emitted by a filter during frame processing.

    Filters append events to :attr:`FilterContext.events` when they
    detect something noteworthy (e.g. face touch, object detection).
    The pipeline engine exposes :meth:`~VideoPipeline.drain_events`
    so the channel layer can drain and dispatch them to hooks.
    """

    kind: str
    """Detection type identifier (e.g. ``"face_touch"``, ``"object"``)."""

    data: Any = None
    """Typed event payload (e.g. :class:`~roomkit.video.events.VideoDetectionEvent`)."""


@dataclass
class FilterContext:
    """Shared state passed to the filter on every frame.

    Updated by the pipeline engine when new vision results arrive.
    The filter uses this to make per-frame decisions without running
    its own detection — vision does the heavy lifting periodically,
    and the filter acts on every frame based on the latest result.
    """

    session_id: str = ""
    """Active session identifier.  Set by the pipeline engine before
    calling filters so that stateful filters can key per-session data.
    """

    last_vision_result: VisionResult | None = None
    """Most recent vision analysis result (updated every vision_interval_ms)."""

    labels_detected: set[str] = field(default_factory=set)
    """Flattened set of labels from the last vision result."""

    censoring: bool = False
    """Whether the filter is currently censoring frames."""

    metadata: dict[str, Any] = field(default_factory=dict)
    """Arbitrary state for custom filter implementations."""

    events: list[FilterEvent] = field(default_factory=list)
    """Events emitted by filters during the current frame processing.

    Drained by the channel layer after each :meth:`process_inbound` call.
    Filters append :class:`FilterEvent` instances here; the channel
    dispatches them to the appropriate hook triggers.
    """

    _frame_objects: SeenObjects | None = field(default=None, init=False, repr=False, compare=False)
    """What the detectors reported on the frame a pipeline is filtering.
    ``None`` outside a pipeline, where a report stands for a whole frame."""

    def _begin_frame(self) -> None:
        """A pipeline hands its filters a new frame: what they report on it
        replaces what they reported on the last one."""
        self._frame_objects = SeenObjects()

    def _show_objects(self, seen: SeenObjects) -> None:
        """Publish one detector's objects beside those the frame's other
        detectors published: a filter further down reads them all."""
        shown = (self._frame_objects or SeenObjects()).beside(seen)
        if self._frame_objects is not None:
            self._frame_objects = shown
        self.labels_detected = set(shown.labels)
        self.metadata["detections"] = shown.placed

    def report_objects(
        self,
        frame_sequence: int,
        detections: Sequence[dict[str, Any]],
        previous_labels: set[str],
    ) -> None:
        """Publish one successful observation, including an empty one.

        Pass the labels this detector reported last for this session:
        ``labels_detected`` also holds those of the frame's other detectors.
        Skipped frames must not report an observation. Each new category
        emits its strongest box, with the first box winning ties.

        A box is [left, top, right, bottom] in pixels: fractions are dropped,
        and a corner before the first pixel is brought to it. A detection
        whose box is none of that is logged: its label is published, without
        an event or an entry in ``metadata["detections"]``.
        """
        self._report_seen(frame_sequence, seen_objects(detections), previous_labels)

    def _report_seen(
        self, frame_sequence: int, seen: SeenObjects, previous_labels: set[str]
    ) -> None:
        best: dict[str, dict[str, Any]] = {}
        for item in seen.placed:
            _validate_object(item)
            label = item["label"]
            if label not in best or item["confidence"] > best[label]["confidence"]:
                best[label] = item

        self._show_objects(seen)
        for label in sorted(best.keys() - previous_labels):
            hit = best[label]
            event = VideoDetectionEvent(
                kind="object",
                labels=[label],
                confidence=hit["confidence"],
                metadata={"box": list(hit["box"])},
                frame_sequence=frame_sequence,
            )
            self.events.append(FilterEvent(kind="object", data=event))


def _validate_object(item: dict[str, Any]) -> None:
    label, confidence = item.get("label"), item.get("confidence")
    if not isinstance(label, str) or not label.strip():
        raise ValueError("Expected a nonempty object label")
    if (
        not isinstance(confidence, (int, float))
        or isinstance(confidence, bool)
        or not 0 <= confidence <= 1
    ):
        raise ValueError("Expected an object confidence between 0 and 1")


class VideoFilterProvider(ABC):
    """Inspect or replace video frames in the pipeline.

    The filter runs on **every** frame (must be fast — no ML, no I/O).
    It uses :class:`FilterContext` populated by periodic vision analysis
    to decide whether to pass through or replace a frame.

    Typical use: censor frames when certain labels are detected
    (person, weapon, NSFW content).
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable filter name."""

    @abstractmethod
    def filter(self, frame: VideoFrame, context: FilterContext) -> VideoFrame:
        """Process a frame, returning the original or a replacement.

        Args:
            frame: The current video frame (raw pixels after decode/resize).
            context: Shared state with latest vision results.

        Returns:
            The original frame to pass through unchanged, or a new
            ``VideoFrame`` to replace it (e.g., black/blurred image).
        """

    def reset(self) -> None:  # noqa: B027
        """Reset internal state."""

    def reset_session(self, session_id: str) -> None:  # noqa: B027
        """Release state for one session without resetting other sessions.

        Stateless filters need no override. Legacy providers receive a global
        reset when the pipeline's final session ends.
        """

    def close(self) -> None:  # noqa: B027
        """Release resources."""
