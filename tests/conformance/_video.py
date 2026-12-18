"""A video channel driven through its transport, filter and vision provider (§12.8)."""

from __future__ import annotations

import base64
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from roomkit.channels.video import VideoChannel
from roomkit.models.framework_event import FrameworkEvent
from roomkit.models.vision_event import VisionEvent
from roomkit.video.base import VideoSession
from roomkit.video.events import BridgeVideoEvent, VideoDetectionEvent
from roomkit.video.pipeline.filter.base import FilterContext, VideoFilterProvider
from roomkit.video.pipeline.filter.mock_face_touch import MockFaceTouchFilter
from roomkit.video.pipeline.overlay import Overlay, OverlayFilter, OverlayRenderer, SubtitleManager
from roomkit.video.video_frame import VideoFrame
from roomkit.video.vision.base import FaceDetection
from roomkit.video.vision.mock import MockVisionProvider
from tests.channel_tasks import settled
from tests.conformance._video_pipeline import (
    VIDEO_PIPELINE_ARGUMENTS,
    VIDEO_PIPELINE_CALLS,
    VIDEO_STAGE_ARGUMENTS,
    ScriptedVideoTransport,
    VideoStages,
    read_stages,
    video_bridge,
    video_stages,
)

if TYPE_CHECKING:
    from roomkit import RoomKit
    from tests.conformance._harness import Harness


@dataclass
class VideoFixture:
    channel: VideoChannel
    backend: ScriptedVideoTransport
    sessions: dict[str, VideoSession] = field(default_factory=dict)
    results: list[dict[str, Any]] = field(default_factory=list)
    stages: VideoStages = field(default_factory=VideoStages)
    vision: MockVisionProvider | None = None
    room_id: str = ""
    rendered: list[str] = field(default_factory=list)

    async def settle(self) -> None:
        await settled(self.channel)

    async def vision_result(self, event: FrameworkEvent) -> None:
        if event.data["channel_id"] == self.channel.channel_id:
            self.results.append(dict(event.data))


class _Pixel(OverlayRenderer):
    """A font-independent probe of text handed to the renderer."""

    overlay_type = "text"

    def __init__(self, rendered: list[str]) -> None:
        self.rendered = rendered

    def render(self, canvas: Any, overlay: Overlay, frame_width: int, frame_height: int) -> Any:
        assert isinstance(overlay.content, str)
        self.rendered.append(overlay.content)
        if overlay.content:
            canvas[0, 0, 0] = overlay.content.encode()[0]
        return canvas


class _Objects(VideoFilterProvider):
    """Replay raw detections, leaving the SDK to compute appearances."""

    name = "objects"

    def __init__(self, frames: dict[str, list[dict[str, Any]]]) -> None:
        self.frames = frames
        self.previous: dict[str, set[str]] = {}

    def filter(self, frame: VideoFrame, context: FilterContext) -> VideoFrame:
        if (hits := self.frames.get(str(frame.sequence))) is not None:
            previous = self.previous.get(context.session_id, set())
            context.report_objects(frame.sequence, hits, previous)
            self.previous[context.session_id] = context.labels_detected.copy()
        return frame

    def reset_session(self, session_id: str) -> None:
        self.previous.pop(session_id, None)

    def reset(self) -> None:
        self.previous.clear()


async def _open(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> None:
    channel_id, room_id = spec["channel_id"], spec["room_id"]
    backend = ScriptedVideoTransport()
    detections: list[VideoFilterProvider] = []
    if "detections" in spec:
        by_frame: dict[int, list[VideoDetectionEvent]] = {}
        for detection in spec["detections"]:
            by_frame.setdefault(detection["frame_sequence"], []).append(
                VideoDetectionEvent(**detection)
            )
        detections.append(MockFaceTouchFilter(by_frame))
    if "object_frames" in spec:
        detections.append(_Objects(spec["object_frames"]))
    rendered: list[str] = []
    if "overlays" in spec or spec.get("subtitles"):
        stage = OverlayFilter([_Pixel(rendered)])
        for overlay in spec.get("overlays", []):
            stage.add_overlay(Overlay(**overlay))
        if spec.get("subtitles"):
            SubtitleManager(kit, stage, room_id=room_id)
        detections.append(stage)
    stages = video_stages(spec)
    vision = None
    if "vision" in spec:
        labels = {"labels": spec["vision_labels"]} if "vision_labels" in spec else {}
        vision = MockVisionProvider(spec["vision"], **labels)
    channel = VideoChannel(
        channel_id,
        backend=backend,
        pipeline=stages.config(detections),
        bridge=video_bridge(spec),
        vision=vision,
        vision_interval_ms=spec.get("vision_interval_ms", 0),
    )
    fixture = VideoFixture(channel, backend, stages=stages, vision=vision, room_id=room_id)
    fixture.rendered = rendered
    harness.video_fixtures[channel_id] = fixture
    kit.on("video_vision_result")(fixture.vision_result)
    kit.register_channel(channel)
    await kit.attach_channel(room_id, channel_id)
    for name in spec["participants"]:
        session = await kit.join(room_id, channel_id, participant_id=name)
        assert isinstance(session, VideoSession)
        fixture.sessions[name] = session
    await settled(channel)


async def _frame(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> None:
    fixture = harness.video_fixtures[spec["channel_id"]]
    frame = VideoFrame(
        data=base64.b64decode(spec["data"], validate=True),
        sequence=spec["sequence"],
        codec="raw_rgb24",
        width=1,
        height=1,
        keyframe=spec.get("keyframe", True),
    )
    await fixture.backend.simulate_video_received(fixture.sessions[spec["participant_id"]], frame)
    await settled(fixture.channel)


async def _replace(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> None:
    channel_id = spec["channel_id"]
    fixture = harness.video_fixtures[channel_id]
    old = fixture.sessions.pop(spec["replaces"])
    await kit.leave(old)
    new = VideoSession(
        id=old.id,
        room_id=fixture.room_id,
        participant_id=spec["participant_id"],
        channel_id=channel_id,
    )
    for session in (new, new, old):
        await fixture.backend.simulate_session_ready(session)
    await kit.join(fixture.room_id, channel_id, session=new)
    fixture.sessions[new.participant_id] = new
    fixture.backend.made[new.participant_id] = new
    await settled(fixture.channel)


async def _disconnect(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> None:
    fixture = harness.video_fixtures[spec["channel_id"]]
    await fixture.backend.simulate_client_disconnected(fixture.sessions[spec["participant_id"]])
    await settled(fixture.channel)


async def _read(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> dict[str, Any]:
    fixture = harness.video_fixtures[spec["channel_id"]]
    return {
        "forwarded": {
            name: [
                base64.b64encode(data).decode("ascii")
                for sid, data in fixture.backend.sent_video
                if sid == session.id
            ]
            for name, session in fixture.sessions.items()
        },
        "vision": fixture.results,
        "rendered": fixture.rendered,
    } | read_stages(
        fixture.stages,
        fixture.backend,
        fixture.sessions,
        fixture.vision.calls if fixture.vision else [],
    )


def video_payload(payload: Any) -> dict[str, Any] | None:
    session = getattr(payload, "session", None)
    if not isinstance(session, VideoSession):
        return None
    data: dict[str, Any] = {"participant_id": session.participant_id}
    if isinstance(payload, BridgeVideoEvent):
        data["sequence"] = payload.frame.sequence
    if isinstance(payload, VideoDetectionEvent):
        data.update(
            kind=payload.kind,
            frame_sequence=payload.frame_sequence,
            confidence=payload.confidence,
            labels=list(payload.labels),
            metadata=dict(payload.metadata),
        )
    if isinstance(payload, VisionEvent):
        data.update(description=payload.description, labels=list(payload.labels))
    return data


def patched_video_event(
    payload: BridgeVideoEvent | VisionEvent, patch: Mapping[str, Any]
) -> BridgeVideoEvent | VisionEvent:
    if isinstance(payload, BridgeVideoEvent):
        frame = dict(patch["frame"])
        frame["data"] = base64.b64decode(frame["data"], validate=True)
        return replace(payload, frame=replace(payload.frame, **frame))
    changes = dict(patch)
    if "faces" in changes:
        changes["faces"] = [FaceDetection(**face) for face in changes["faces"]]
    return replace(payload, **changes)


VIDEO_CALLS = {
    "video.open": _open,
    "video.frame": _frame,
    "video.replace": _replace,
    "video.disconnect": _disconnect,
    "video.read": _read,
    **VIDEO_PIPELINE_CALLS,
}
VIDEO_ARGUMENTS = {
    "video.open": {
        "channel_id",
        "room_id",
        "participants",
        "bridge",
        "vision",
        "detections",
        "object_frames",
        "overlays",
        "subtitles",
    }
    | VIDEO_STAGE_ARGUMENTS,
    "video.frame": {"channel_id", "participant_id", "sequence", "data", "keyframe"},
    "video.replace": {"channel_id", "participant_id", "replaces"},
    "video.disconnect": {"channel_id", "participant_id"},
    "video.read": {"channel_id"},
    **VIDEO_PIPELINE_ARGUMENTS,
}
