"""Camera and screen collection uses the same admission gates as conference audio."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import replace

import pytest

from roomkit import ConferenceChannel, MockConferenceBackend, RoomKit
from roomkit.channels.ai import AIChannel
from roomkit.conference.models import TrackKind
from roomkit.models.enums import Access, ChannelCategory, HookExecution, HookTrigger
from roomkit.models.hook import HookResult
from roomkit.models.vision_event import VisionEvent
from roomkit.providers.ai.mock import MockAIProvider
from roomkit.video.pipeline.config import VideoPipelineConfig
from roomkit.video.pipeline.decoder.mock import MockVideoDecoderProvider
from roomkit.video.video_frame import VideoFrame
from roomkit.video.vision.base import VisionResult
from roomkit.video.vision.mock import MockVisionProvider
from roomkit.voice.stt.mock import MockSTTProvider
from tests.test_framework import SimpleChannel
from tests.test_video_ai_integration import _analysed, _ask, _raw_frame


async def _room(
    kit: RoomKit, channel: ConferenceChannel, backend: MockConferenceBackend, room: str = "r1"
) -> None:
    await kit.create_room(room)
    await kit.attach_channel(room, channel.channel_id)
    await backend.simulate_participant_joined(room, "alice")


async def test_the_next_turn_reads_the_shared_screen_only_while_it_is_live() -> None:
    backend = MockConferenceBackend()
    vision = MockVisionProvider(descriptions=["a diagram"])
    channel = ConferenceChannel(
        "conf",
        backend=backend,
        video_pipeline=VideoPipelineConfig(vision=vision),
        stt=MockSTTProvider(),
        vision_kinds=[TrackKind.SCREEN_SHARE],
    )
    model = MockAIProvider(responses=["A diagram."])
    async with RoomKit() as kit:
        kit.register_channel(channel)
        kit.register_channel(AIChannel("ai", provider=model))
        kit.register_channel(SimpleChannel("sms"))
        await _room(kit, channel, backend)
        await kit.attach_channel("r1", "ai", category=ChannelCategory.INTELLIGENCE)
        await kit.attach_channel("r1", "sms")
        cam = await backend.simulate_track_published("r1", "alice", TrackKind.VIDEO)
        mic = await backend.simulate_track_published("r1", "alice")
        screen = await backend.simulate_track_published("r1", "alice", TrackKind.SCREEN_SHARE)
        assert cam.id not in backend.subscriptions
        assert set(channel.active_lanes) == {mic.id}
        done = _analysed(kit)
        await backend.simulate_video(screen, _raw_frame(0))
        await asyncio.wait_for(done.wait(), 2)
        assert not model.calls
        await _ask(kit)
        assert "<vision>\nDescription: Screen share of alice: a diagram" in str(
            model.calls[-1].messages[-1].content
        )
        await backend.simulate_track_muted(screen.id)
        await _ask(kit)
        assert "<vision>" not in str(model.calls[-1].messages[-1].content)
        done.clear()
        await backend.simulate_track_unmuted(screen.id)
        await backend.simulate_video(screen, _raw_frame(1))
        await asyncio.wait_for(done.wait(), 2)
        await backend.simulate_participant_left("r1", "alice")
        await _ask(kit)
        assert "<vision>" not in str(model.calls[-1].messages[-1].content)
        await channel.unplug_vision()
        assert mic.id in backend.subscriptions


class _Delayed(MockVisionProvider):
    def __init__(self) -> None:
        super().__init__()
        self.started: asyncio.Queue[int] = asyncio.Queue()
        self.release = asyncio.Event()

    async def analyze_frame(self, frame: VideoFrame, **kwargs: object) -> VisionResult:  # type: ignore[override]
        self.started.put_nowait(frame.sequence)
        await self.release.wait()
        return VisionResult(description="A view")

    async def next(self) -> int:
        return await asyncio.wait_for(self.started.get(), 2)


async def test_per_room_bound_and_latest_pending_frame() -> None:
    backend = MockConferenceBackend()
    vision = _Delayed()
    channel = ConferenceChannel(
        "conf", backend=backend, vision=vision, max_concurrent_analyses=1, vision_interval_ms=0
    )
    async with RoomKit() as kit:
        kit.register_channel(channel)
        await _room(kit, channel, backend)
        await _room(kit, channel, backend, "r2")
        a = await backend.simulate_track_published("r1", "alice", TrackKind.VIDEO)
        b = await backend.simulate_track_published("r1", "alice", TrackKind.SCREEN_SHARE)
        c = await backend.simulate_track_published("r2", "alice", TrackKind.VIDEO)
        await backend.simulate_video(a, _raw_frame(1))
        assert await vision.next() == 1
        for i in range(2, 5):
            await backend.simulate_video(b, _raw_frame(i))
        await backend.simulate_video(c, _raw_frame(5))
        assert await vision.next() == 5
        vision.release.set()
        assert await vision.next() == 4
        await channel.unplug_vision()
        assert vision.started.empty()


async def test_revocation_during_hook_discards_the_old_session() -> None:
    backend = MockConferenceBackend()
    channel = ConferenceChannel("conf", backend=backend, vision=MockVisionProvider())
    async with RoomKit() as kit:
        kit.register_channel(channel)
        await _room(kit, channel, backend)
        track = await backend.simulate_track_published("r1", "alice", TrackKind.VIDEO)
        reached = asyncio.Event()
        resume = asyncio.Event()
        done = _analysed(kit)

        @kit.hook(HookTrigger.ON_VISION_RESULT, execution=HookExecution.SYNC)
        async def wait_for_access(event: VisionEvent, context: object) -> HookResult:
            assert (event.participant_id, event.track_id) == ("alice", track.id)
            reached.set()
            with suppress(asyncio.CancelledError):
                await resume.wait()
            return HookResult.allow()

        await backend.simulate_video(track, _raw_frame(0))
        await asyncio.wait_for(reached.wait(), 2)
        await kit.set_access("r1", "conf", Access.NONE)
        resume.set()
        await channel.unplug_vision()
        assert not done.is_set()


class _Decode(MockVideoDecoderProvider):
    def decode(self, frame: VideoFrame) -> VideoFrame:
        super().decode(frame)
        return replace(frame, codec="raw_rgb24")


async def test_decode_precedes_per_track_sampling() -> None:
    backend = MockConferenceBackend()
    vision = MockVisionProvider()
    decoder = _Decode()
    channel = ConferenceChannel(
        "conf", backend=backend, vision=vision, video_pipeline=VideoPipelineConfig(decoder=decoder)
    )
    async with RoomKit() as kit:
        kit.register_channel(channel)
        await _room(kit, channel, backend)
        a = await backend.simulate_track_published("r1", "alice", TrackKind.VIDEO)
        b = await backend.simulate_track_published("r1", "alice", TrackKind.SCREEN_SHARE)
        done = _analysed(kit)
        for track, ts in ((a, 0), (a, 1999), (b, 1999), (a, 2000)):
            done.clear()
            await backend.simulate_video(
                track, replace(_raw_frame(ts), codec="h264", timestamp_ms=float(ts))
            )
            if track is b or ts != 1999:
                await asyncio.wait_for(done.wait(), 2)
            else:
                await asyncio.sleep(0)
        assert decoder.call_count == 4
        assert all(f.is_raw for f in vision.calls)
        assert [f.sequence for f in vision.calls] == [0, 1999, 2000]


def test_encrypted_video_and_invalid_options_are_rejected() -> None:
    backend = MockConferenceBackend()
    with pytest.raises(ValueError, match="encrypted"):
        ConferenceChannel("conf", backend=backend, e2ee=True, vision=MockVisionProvider())
    with pytest.raises(ValueError, match="vision_kinds"):
        ConferenceChannel("conf", backend=backend, vision_kinds=[TrackKind.AUDIO])
    with pytest.raises(ValueError, match="max_concurrent"):
        ConferenceChannel("conf", backend=backend, max_concurrent_analyses=0)
