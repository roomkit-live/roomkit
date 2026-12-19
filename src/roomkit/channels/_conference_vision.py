"""Per-publication video processing for a conference's incoming tracks."""

from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any
from uuid import uuid4
from weakref import WeakSet, WeakValueDictionary

from roomkit import _clock

# Read through the module, so an override of its budgets applies here too.
from roomkit.channels import _conference_activity
from roomkit.channels._conference_operations import ConferenceResource
from roomkit.channels._video_hooks import VideoHooksMixin
from roomkit.conference.models import TrackKind
from roomkit.core.task_utils import acting_tasks
from roomkit.video.base import VideoSession, VideoSessionState
from roomkit.video.pipeline.engine import VideoPipeline

if TYPE_CHECKING:
    from collections.abc import Iterable

    from roomkit.channels._conference_activity import RoomActivity
    from roomkit.channels._conference_operations import ConferenceOperations
    from roomkit.conference.models import ConferenceTrack
    from roomkit.video.events import VideoDetectionEvent
    from roomkit.video.pipeline.config import VideoPipelineConfig
    from roomkit.video.video_frame import VideoFrame
    from roomkit.video.vision.base import VisionProvider, VisionResult

logger = logging.getLogger("roomkit.channels.conference")
_VIDEO = frozenset((TrackKind.VIDEO, TrackKind.SCREEN_SHARE))


@dataclass
class _Lane:
    track: ConferenceTrack
    session: VideoSession
    slots: asyncio.Semaphore
    pending: VideoFrame | None = None
    worker: asyncio.Task[None] | None = None


@dataclass(eq=False)
class VideoSnapshot:
    """Changes since a publication or roster lookup started, kept only while it awaits."""

    room_id: str
    departed: set[str] = field(default_factory=set)
    removed: set[str] = field(default_factory=set)
    muted: dict[tuple[str, str, TrackKind], bool] = field(default_factory=dict)
    revoked: bool = False

    def current(self, track: ConferenceTrack) -> bool:
        if track.kind == TrackKind.AUDIO:
            return True
        if self.revoked or track.id in self.removed or track.participant_id in self.departed:
            return False
        key = (track.id, track.participant_id, track.kind)
        if key in self.muted:
            track.muted = self.muted[key]
        return True


class ConferenceVision(VideoHooksMixin):
    """Decode every frame in order. Only the latest eligible view waits for inference."""

    def __init__(
        self,
        channel_id: str,
        operations: ConferenceOperations,
        activity: RoomActivity,
        provider: VisionProvider | None,
        config: VideoPipelineConfig | None,
        interval: float,
        kinds: Iterable[TrackKind] | None,
        limit: int,
    ) -> None:
        self.channel_id = channel_id
        self._operations = operations
        self._activity = activity
        self._framework = None
        self._vision = provider
        self._interval = interval
        self._limit = limit
        self._kinds = _VIDEO if kinds is None else frozenset(kinds)
        if not self._kinds or not self._kinds <= _VIDEO:
            raise ValueError("vision_kinds must select video or screen_share")
        if not math.isfinite(interval) or interval < 0 or type(limit) is not int or limit < 1:
            raise ValueError("Invalid vision_interval_ms or max_concurrent_analyses")
        if config is not None and config.vision is not None:
            if provider is not None and provider is not config.vision:
                raise ValueError("Choose one conference vision provider")
            self._vision = config.vision
        # The hot-pluggable slot owns the provider independently of the stages.
        self._video_pipeline = VideoPipeline(replace(config, vision=None)) if config else None
        self._session_bindings: dict[str, _Lane] = {}
        self._lanes: dict[str, _Lane] = {}
        self._snapshots: WeakSet[VideoSnapshot] = WeakSet()
        # The tasks inside integrator hooks: no source's stop cuts them.
        self._in_hooks: set[asyncio.Task[Any]] = set()
        self._gates: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._quotas: WeakValueDictionary[str, asyncio.Semaphore] = WeakValueDictionary()
        self._last_vision_ts = {}
        self._last_vision_results = {}
        self._room_vision = {}
        self._vision_epochs = {}

    def subscription_gate(self, track_id: str) -> asyncio.Lock:
        return self._gates.setdefault(track_id, asyncio.Lock())

    def observe(self, room_id: str) -> VideoSnapshot:
        snapshot = VideoSnapshot(room_id)
        self._snapshots.add(snapshot)
        return snapshot

    def pending(self, room_id: str) -> list[VideoSnapshot]:
        return [s for s in self._snapshots if s.room_id == room_id]

    def stop_room(self, room_id: str) -> None:
        for snapshot in self.pending(room_id):
            snapshot.revoked = True
        for lane in list(self._lanes.values()):
            if lane.track.room_id == room_id:
                self.stop(lane.track.id)

    def consumes(self, kind: TrackKind) -> bool:
        return self._vision is not None and kind in self._kinds

    def start(self, track: ConferenceTrack) -> None:
        if track.muted or not self.consumes(track.kind) or track.id in self._lanes:
            return
        # A cancelled analysis may still hold a permit after the last track leaves.
        shared = self._quotas.setdefault(track.room_id, asyncio.Semaphore(self._limit))
        session = VideoSession(
            id=uuid4().hex,
            room_id=track.room_id,
            participant_id=track.participant_id,
            channel_id=self.channel_id,
            state=VideoSessionState.ACTIVE,
            provider_session_id=track.id,
        )
        lane = _Lane(track, session, shared)
        self._lanes[track.id] = self._session_bindings[session.id] = lane

    def active(self, room_id: str) -> bool:
        return any(lane.track.room_id == room_id for lane in self._lanes.values())

    def stop_all(self, caller: asyncio.Task[object] | None = None) -> None:
        for snapshot in self._snapshots:
            snapshot.revoked = True
        for track_id in list(self._lanes):
            self.stop(track_id, caller)

    def stop(self, track_id: str, caller: asyncio.Task[object] | None = None) -> None:
        lane = self._lanes.pop(track_id, None)
        if lane is None:
            return
        session_id = lane.session.id
        lane.session.state = VideoSessionState.ENDED
        self._session_bindings.pop(session_id)
        self._forget_session_vision(session_id)
        self._last_vision_ts.pop(session_id, None)
        self._last_vision_results.pop(session_id, None)
        lane.pending = None
        # The provider's answer is of no use any more. A hook already running
        # ends on its own: it is often what stopped the source, and has the
        # rest of its work to do. What it allows is discarded.
        spared = {caller, asyncio.current_task(), *self._in_hooks}
        if lane.worker and lane.worker not in spared:
            lane.worker.cancel()
        if self._video_pipeline:
            try:
                self._video_pipeline.reset(session_id)
            except Exception:
                logger.exception("Could not reset a retired conference video session")

    def _vision_source(self, session: VideoSession) -> dict[str, str]:
        track = self._session_bindings[session.id].track
        return {"participant_id": track.participant_id, "track_id": track.id}

    def _note_room_vision(self, session: VideoSession, room_id: str, result: VisionResult) -> None:
        track = self._session_bindings[session.id].track
        kind = "Camera" if track.kind == TrackKind.VIDEO else "Screen share"
        description = f"{kind} of {track.participant_id}: {result.description}"
        super()._note_room_vision(session, room_id, replace(result, description=description))

    def feed(self, track: ConferenceTrack, frame: VideoFrame) -> None:
        """Take one frame of a track. Never waits: what is awaited here holds
        the track's next frames."""
        lane = self._lanes.get(track.id)
        if (
            lane is None
            or lane.track.room_id != track.room_id
            or lane.track.participant_id != track.participant_id
            or lane.track.kind != track.kind
            or track.muted
            or not self.consumes(track.kind)
        ):
            return
        session = lane.session
        if self._video_pipeline:
            processed = self._video_pipeline.process_inbound(session.id, frame)
            for event in self._video_pipeline.drain_events(session.id):
                if event.data is not None:
                    event.data.session = session
                    self._tell_detection(lane, event.data)
            if processed is None:
                return
            frame = processed
        if frame.is_encoded:
            return
        lane.pending = frame
        if lane.worker is None or lane.worker.done():
            lane.worker = asyncio.create_task(
                self._run(lane), name=f"conference-vision:{session.id}"
            )

    def _tell_detection(self, lane: _Lane, event: VideoDetectionEvent) -> None:
        """Start a detection's hooks as work of the room, off the frames' path."""
        telling = self._activity.spawn(lane.track.room_id, self._run_detection_hooks(lane, event))
        self._in_hooks.add(telling)
        telling.add_done_callback(self._in_hooks.discard)

    async def _run_detection_hooks(self, lane: _Lane, event: VideoDetectionEvent) -> None:
        """Run them to their end, unless the source stopped before they started."""
        if self._session_bindings.get(lane.session.id) is lane:
            await self._fire_video_detection_hook(lane.session, event, lane.track.room_id)

    async def _run(self, lane: _Lane) -> None:
        session = lane.session
        try:
            while lane.pending is not None:
                async with lane.slots:
                    if self._session_bindings.get(session.id) is not lane:
                        return
                    frame, lane.pending = lane.pending, None
                    now = frame.timestamp_ms
                    if now is None:
                        now = _clock.monotonic() * 1000.0
                    last = self._last_vision_ts.get(session.id)
                    if self._interval and last is not None and now - last < self._interval:
                        continue
                    await self._analyze_frame(session, frame, session.room_id)
        except Exception:
            logger.exception("Conference frame analysis failed")

    async def _request_vision(self, vision: VisionProvider, frame: VideoFrame) -> VisionResult:
        # The result hook may unplug vision. Only the provider call owns a lease.
        with self._operations.use(ConferenceResource.VISION, what="analyzing conference video"):
            return await vision.analyze_frame(frame)

    async def _publish_vision(
        self,
        session: VideoSession,
        binding: object,
        result: VisionResult,
        room_id: str,
        elapsed_ms: float,
    ) -> None:
        """Publish a result as work of its room: a detach or a close waits for
        its hooks, on the budget it gives every announcement."""
        worker = asyncio.current_task()
        assert worker is not None
        self._in_hooks.add(worker)
        try:
            async with self._activity.track(room_id):
                await super()._publish_vision(session, binding, result, room_id, elapsed_ms)
        finally:
            self._in_hooks.discard(worker)

    async def cut_hooks(self) -> None:
        """Cut the hooks a channel's close waited for in vain, but not one the
        close is called from."""
        left = self._in_hooks - acting_tasks()
        for task in left:
            task.cancel()
        if left:
            await asyncio.wait(left, timeout=_conference_activity.CANCEL_GRACE_S)

    def unplug(self, caller: asyncio.Task[object] | None = None) -> VisionProvider | None:
        provider, self._vision = self._vision, None
        self.stop_all(caller)
        return provider

    async def close(self) -> None:
        provider = self.unplug()
        try:
            if provider is not None:
                await provider.close()
        finally:
            if self._video_pipeline:
                await self._video_pipeline.aclose()
