"""Camera and screen collection uses the same admission gates as conference audio."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from copy import deepcopy
from dataclasses import replace

import pytest

from roomkit import ConferenceChannel, MockConferenceBackend, RoomKit
from roomkit.channels.ai import AIChannel
from roomkit.conference.models import (
    BotSession,
    ConferenceGrants,
    ConferenceParticipant,
    TrackKind,
)
from roomkit.models.enums import Access, ChannelCategory, HookExecution, HookTrigger
from roomkit.models.hook import HookResult
from roomkit.models.vision_event import VisionEvent
from roomkit.providers.ai.mock import MockAIProvider
from roomkit.video.events import VideoDetectionEvent
from roomkit.video.pipeline.config import VideoPipelineConfig
from roomkit.video.pipeline.decoder.mock import MockVideoDecoderProvider
from roomkit.video.pipeline.filter.base import FilterContext, FilterEvent
from roomkit.video.pipeline.filter.mock import MockVideoFilterProvider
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
        await backend.simulate_participant_joined("r1", "bob")
        mic = await backend.simulate_track_published("r1", "bob")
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


@pytest.mark.parametrize("stop", ["mute", "unpublish", "leave", "access", "unplug"])
async def test_a_result_hook_outlives_its_source_but_not_its_result(stop: str) -> None:
    backend = MockConferenceBackend()
    channel = ConferenceChannel("conf", backend=backend, vision=MockVisionProvider())
    model = MockAIProvider(responses=["No view."])
    async with RoomKit() as kit:
        kit.register_channel(channel)
        kit.register_channel(AIChannel("ai", provider=model))
        kit.register_channel(SimpleChannel("sms"))
        await _room(kit, channel, backend)
        await kit.attach_channel("r1", "ai", category=ChannelCategory.INTELLIGENCE)
        await kit.attach_channel("r1", "sms")
        track = await backend.simulate_track_published("r1", "alice", TrackKind.VIDEO)
        reached, resume, ended = asyncio.Event(), asyncio.Event(), asyncio.Event()
        published = _analysed(kit)

        @kit.hook(HookTrigger.ON_VISION_RESULT, execution=HookExecution.SYNC)
        async def moderate(event: VisionEvent, context: object) -> HookResult:
            assert (event.participant_id, event.track_id) == ("alice", track.id)
            reached.set()
            await resume.wait()
            ended.set()
            return HookResult.allow()

        await backend.simulate_video(track, _raw_frame(0))
        await asyncio.wait_for(reached.wait(), 2)
        match stop:
            case "mute":
                await backend.simulate_track_muted(track.id)
            case "unpublish":
                await backend.simulate_track_unpublished(track.id)
            case "leave":
                await backend.simulate_participant_left("r1", "alice")
            case "access":
                await kit.set_access("r1", "conf", Access.NONE)
            case "unplug":
                await channel.unplug_vision()
        resume.set()
        await asyncio.wait_for(ended.wait(), 2)
        await _ask(kit)
        assert "<vision>" not in str(model.calls[-1].messages[-1].content)
        assert not published.is_set()


class _Detect(MockVideoFilterProvider):
    """Reports one detection, on the frame numbered 0."""

    def filter(self, frame: VideoFrame, context: FilterContext) -> VideoFrame:
        if frame.sequence == 0:
            seen = VideoDetectionEvent(session=None, kind="object_detected", labels=["dog"])
            context.events.append(FilterEvent(kind=seen.kind, data=seen))
        return super().filter(frame, context)


def _detecting(backend: MockConferenceBackend) -> ConferenceChannel:
    return ConferenceChannel(
        "conf",
        backend=backend,
        vision=MockVisionProvider(),
        video_pipeline=VideoPipelineConfig(filters=[_Detect()]),
        vision_interval_ms=0,
    )


_VIDEO_HOOKS = [
    (HookTrigger.ON_VISION_RESULT, HookExecution.SYNC),
    (HookTrigger.ON_VIDEO_DETECTION, HookExecution.ASYNC),
]


async def test_a_slow_detection_hook_does_not_hold_the_next_frames() -> None:
    backend = MockConferenceBackend()
    channel = _detecting(backend)
    async with RoomKit() as kit:
        kit.register_channel(channel)
        await _room(kit, channel, backend)
        track = await backend.simulate_track_published("r1", "alice", TrackKind.VIDEO)
        reached, resume = asyncio.Event(), asyncio.Event()
        analysed = _analysed(kit)
        detected: list[tuple[str | None, list[str]]] = []

        @kit.hook(HookTrigger.ON_VIDEO_DETECTION, execution=HookExecution.ASYNC)
        async def ask_somebody(event: VideoDetectionEvent, context: object) -> None:
            reached.set()
            await resume.wait()
            detected.append((event.session.participant_id, event.labels))

        async with asyncio.timeout(2):
            await backend.simulate_video(track, _raw_frame(0))
            await reached.wait()
            await backend.simulate_video(track, _raw_frame(1))
            await analysed.wait()
        assert detected == []
        resume.set()
        await kit.detach_channel("r1", "conf")
        assert detected == [("alice", ["dog"])]


async def test_a_detection_hook_does_not_start_once_its_source_stopped() -> None:
    backend = MockConferenceBackend()
    channel = _detecting(backend)
    async with RoomKit() as kit:
        kit.register_channel(channel)
        await _room(kit, channel, backend)
        track = await backend.simulate_track_published("r1", "alice", TrackKind.VIDEO)
        detected: list[VideoDetectionEvent] = []

        @kit.hook(HookTrigger.ON_VIDEO_DETECTION, execution=HookExecution.ASYNC)
        async def note(event: VideoDetectionEvent, context: object) -> None:
            detected.append(event)

        await backend.simulate_video(track, _raw_frame(0))
        await backend.simulate_track_muted(track.id)
        await kit.detach_channel("r1", "conf")
        assert detected == []


@pytest.mark.parametrize(("trigger", "execution"), _VIDEO_HOOKS)
async def test_the_conference_does_not_end_under_a_running_video_hook(
    trigger: HookTrigger, execution: HookExecution
) -> None:
    backend = MockConferenceBackend()
    channel = _detecting(backend)
    async with RoomKit() as kit:
        kit.register_channel(channel)
        await _room(kit, channel, backend)
        track = await backend.simulate_track_published("r1", "alice", TrackKind.VIDEO)
        reached, over = asyncio.Event(), asyncio.Event()
        ended_during_the_hook: list[bool] = []

        @kit.hook(trigger, execution=execution)
        async def note(event: object, context: object) -> HookResult:
            reached.set()
            with suppress(TimeoutError):
                await asyncio.wait_for(over.wait(), 0.05)
            ended_during_the_hook.append(over.is_set())
            return HookResult.allow()

        @kit.on("conference_ended")
        async def ended(event: object) -> None:
            over.set()

        await backend.simulate_video(track, _raw_frame(0))
        await asyncio.wait_for(reached.wait(), 2)
        await kit.detach_channel("r1", "conf")
        assert over.is_set()
        assert ended_during_the_hook == [False]


@pytest.mark.parametrize(("trigger", "execution"), _VIDEO_HOOKS)
async def test_a_close_cuts_a_video_hook_past_its_budget(
    trigger: HookTrigger, execution: HookExecution, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("roomkit.channels._conference_activity.DRAIN_TIMEOUT_S", 0.01)
    backend = MockConferenceBackend()
    channel = _detecting(backend)
    reached, cut = asyncio.Event(), asyncio.Event()
    async with RoomKit() as kit:
        kit.register_channel(channel)
        await _room(kit, channel, backend)
        track = await backend.simulate_track_published("r1", "alice", TrackKind.VIDEO)

        @kit.hook(trigger, execution=execution)
        async def hang(event: object, context: object) -> HookResult:
            reached.set()
            try:
                await asyncio.Event().wait()
            finally:
                cut.set()
            return HookResult.allow()

        await backend.simulate_video(track, _raw_frame(0))
        await asyncio.wait_for(reached.wait(), 2)
        await channel.close()
        assert cut.is_set()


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
        for track, ts in ((a, 0), (a, 1999), (b, 1999), (b, 1), (a, 2000)):
            done.clear()
            await backend.simulate_video(
                track, replace(_raw_frame(ts), codec="h264", timestamp_ms=float(ts))
            )
            if (track is b and ts == 1999) or ts in (0, 2000):
                await asyncio.wait_for(done.wait(), 2)
            else:
                await asyncio.sleep(0)
        assert decoder.call_count == 5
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


@pytest.mark.parametrize("kind", [TrackKind.VIDEO, TrackKind.AUDIO])
async def test_departure_during_a_subscription(
    kind: TrackKind, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = MockConferenceBackend()
    channel = ConferenceChannel(
        "conf", backend=backend, stt=MockSTTProvider(), vision=MockVisionProvider()
    )
    entered = asyncio.Event()
    release = asyncio.Event()
    subscribe = backend.subscribe_track

    async def delayed(bot: BotSession, track_id: str) -> None:
        entered.set()
        await release.wait()
        await subscribe(bot, track_id)

    async with RoomKit() as kit:
        kit.register_channel(channel)
        await _room(kit, channel, backend)
        monkeypatch.setattr(backend, "subscribe_track", delayed)
        task = asyncio.create_task(backend.simulate_track_published("r1", "alice", kind))
        await asyncio.wait_for(entered.wait(), 2)
        await backend.simulate_participant_left("r1", "alice")
        release.set()
        track = await task
        assert track.id not in backend.subscriptions
        assert not channel.active_lanes
        assert not channel.info["rooms"]["r1"]["vision_active"]


async def test_unplug_after_bot_loss_cancels_rejoin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("roomkit.channels._conference_session.REJOIN_DELAYS_S", (0,))
    backend = MockConferenceBackend()
    channel = ConferenceChannel("conf", backend=backend, vision=MockVisionProvider())
    async with RoomKit() as kit:
        kit.register_channel(channel)
        await _room(kit, channel, backend)
        await backend.simulate_bot_disconnected(backend.bots[0])
        await channel.unplug_vision()
        await asyncio.gather(*channel._room("r1").tasks)
        assert backend.bots == []


@pytest.mark.parametrize("during_listing", [False, True])
async def test_unpublished_screen_is_not_recovered_by_hotplug(
    monkeypatch: pytest.MonkeyPatch, during_listing: bool
) -> None:
    backend = MockConferenceBackend()
    channel = ConferenceChannel("conf", backend=backend, stt=MockSTTProvider())
    async with RoomKit() as kit:
        kit.register_channel(channel)
        await _room(kit, channel, backend)
        screen = await backend.simulate_track_published("r1", "alice", TrackKind.SCREEN_SHARE)
        listing = backend.list_participants

        async def stale(room_id: str) -> list[ConferenceParticipant]:
            people = deepcopy(await listing(room_id))
            await backend.simulate_track_unpublished(screen.id)
            return people

        if during_listing:
            monkeypatch.setattr(backend, "list_participants", stale)
        else:
            await backend.simulate_track_unpublished(screen.id)
        await channel.plug_vision(MockVisionProvider())
        assert screen.id not in backend.subscriptions


async def test_reset_failure_cannot_keep_a_revoked_screen_in_the_next_turn() -> None:
    class Faulty(_Decode):
        def reset_session(self, session_id: str) -> None:
            raise RuntimeError("test reset failure")

    backend = MockConferenceBackend()
    channel = ConferenceChannel(
        "conf",
        backend=backend,
        vision=MockVisionProvider(),
        video_pipeline=VideoPipelineConfig(decoder=Faulty()),
    )
    model = MockAIProvider(responses=["No view."])
    async with RoomKit() as kit:
        kit.register_channel(channel)
        await _room(kit, channel, backend)
        kit.register_channel(AIChannel("ai", provider=model))
        kit.register_channel(SimpleChannel("sms"))
        await kit.attach_channel("r1", "ai", category=ChannelCategory.INTELLIGENCE)
        await kit.attach_channel("r1", "sms")
        await backend.simulate_track_published("r1", "alice", TrackKind.VIDEO)
        screen = await backend.simulate_track_published("r1", "alice", TrackKind.SCREEN_SHARE)
        done = _analysed(kit)
        await backend.simulate_video(screen, _raw_frame(1))
        await asyncio.wait_for(done.wait(), 2)
        await kit.set_access("r1", "conf", Access.NONE)
        await _ask(kit)
        assert "<vision>" not in str(model.calls[-1].messages[-1].content)


async def test_muting_the_last_track_keeps_the_room_quota() -> None:
    class SlowCancel(_Delayed):
        async def analyze_frame(self, frame: VideoFrame, **kwargs: object) -> VisionResult:  # type: ignore[override]
            with suppress(asyncio.CancelledError):
                return await super().analyze_frame(frame)
            await self.release.wait()
            return VisionResult(description="late")

    backend = MockConferenceBackend()
    vision = SlowCancel()
    channel = ConferenceChannel("conf", backend=backend, vision=vision, max_concurrent_analyses=1)
    async with RoomKit() as kit:
        kit.register_channel(channel)
        await _room(kit, channel, backend)
        track = await backend.simulate_track_published("r1", "alice", TrackKind.VIDEO)
        await backend.simulate_video(track, _raw_frame(1))
        assert await vision.next() == 1
        await backend.simulate_track_muted(track.id)
        await backend.simulate_track_unmuted(track.id)
        await backend.simulate_video(track, _raw_frame(2))
        await asyncio.sleep(0)
        vision.release.set()
        assert vision.started.empty()
        assert await vision.next() == 2


async def test_hook_can_unplug_the_current_provider() -> None:
    closed = asyncio.Event()

    class Provider(MockVisionProvider):
        async def close(self) -> None:
            closed.set()

    backend = MockConferenceBackend()
    channel = ConferenceChannel("conf", backend=backend, vision=Provider())
    async with RoomKit() as kit:
        kit.register_channel(channel)
        await _room(kit, channel, backend)

        @kit.hook(HookTrigger.ON_VISION_RESULT, execution=HookExecution.SYNC, timeout=0.5)
        async def unplug(event: VisionEvent, context: object) -> HookResult:
            await channel.unplug_vision()
            return HookResult.allow()

        track = await backend.simulate_track_published("r1", "alice", TrackKind.VIDEO)
        await backend.simulate_video(track, _raw_frame(0))
        await asyncio.wait_for(closed.wait(), 2)
        assert not channel.info["vision_configured"]


async def test_reopening_access_during_unsubscribe_preserves_the_new_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = MockConferenceBackend()
    channel = ConferenceChannel("conf", backend=backend, vision=MockVisionProvider())
    entered = asyncio.Event()
    resume = asyncio.Event()
    unsubscribe = backend.unsubscribe_track

    async def delayed(bot: BotSession, track_id: str) -> None:
        await unsubscribe(bot, track_id)
        entered.set()
        await resume.wait()

    async with RoomKit() as kit:
        kit.register_channel(channel)
        await _room(kit, channel, backend)
        cam = await backend.simulate_track_published("r1", "alice", TrackKind.VIDEO)
        monkeypatch.setattr(backend, "unsubscribe_track", delayed)
        await kit.set_access("r1", "conf", Access.NONE)
        await asyncio.wait_for(entered.wait(), 2)
        await kit.set_access("r1", "conf", Access.READ_WRITE)
        await asyncio.sleep(0)
        resume.set()
        await asyncio.gather(*channel._room("r1").tasks)
        done = _analysed(kit)
        assert await backend.simulate_video(cam, _raw_frame(0))
        await asyncio.wait_for(done.wait(), 2)


async def test_restoring_access_during_subscribe_preserves_the_new_subscription(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = MockConferenceBackend()
    channel = ConferenceChannel("conf", backend=backend, vision=MockVisionProvider())
    entered = asyncio.Event()
    resume = asyncio.Event()
    subscribe = backend.subscribe_track

    async def delayed(bot: BotSession, track_id: str) -> None:
        if not entered.is_set():
            entered.set()
            await resume.wait()
        await subscribe(bot, track_id)

    async with RoomKit() as kit:
        kit.register_channel(channel)
        await _room(kit, channel, backend)
        monkeypatch.setattr(backend, "subscribe_track", delayed)
        task = asyncio.create_task(
            backend.simulate_track_published("r1", "alice", TrackKind.VIDEO)
        )
        await asyncio.wait_for(entered.wait(), 2)
        await kit.set_access("r1", "conf", Access.NONE)
        await asyncio.sleep(0)
        await kit.set_access("r1", "conf", Access.READ_WRITE)
        await asyncio.sleep(0)
        resume.set()
        track = await task
        await asyncio.gather(*channel._room("r1").tasks)
        done = _analysed(kit)
        assert await backend.simulate_video(track, _raw_frame(0))
        await asyncio.wait_for(done.wait(), 2)


@pytest.mark.parametrize(
    ("kind", "change"),
    [(TrackKind.VIDEO, "toggle"), (TrackKind.AUDIO, "toggle"), (TrackKind.VIDEO, "unplug")],
)
async def test_a_publication_pending_on_the_join_follows_what_the_channel_consumes_after_it(
    kind: TrackKind, change: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = MockConferenceBackend()
    channel = ConferenceChannel(
        "conf", backend=backend, stt=MockSTTProvider(), vision=MockVisionProvider()
    )
    entered = asyncio.Event()
    resume = asyncio.Event()
    join = backend.join_as_bot

    async def delayed(room_id: str, identity: str, grants: ConferenceGrants) -> BotSession:
        entered.set()
        await resume.wait()
        return await join(room_id, identity, grants)

    async with RoomKit() as kit:
        kit.register_channel(channel)
        await kit.create_room("r1")
        await kit.attach_channel("r1", "conf")
        monkeypatch.setattr(backend, "join_as_bot", delayed)
        task = asyncio.create_task(backend.simulate_track_published("r1", "alice", kind))
        await asyncio.wait_for(entered.wait(), 2)
        if change == "toggle":
            await kit.mute("r1", "conf")
            await kit.unmute("r1", "conf")
        else:
            await channel.unplug_vision()
        resume.set()
        track = await task
        wanted = change == "toggle"
        assert backend.subscriptions == ({track.id} if wanted else set())
        assert any(call.method == "subscribe_track" for call in backend.calls) == wanted


async def test_cancelled_unplug_still_retires_the_bot(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = MockConferenceBackend()
    channel = ConferenceChannel("conf", backend=backend, vision=MockVisionProvider())
    entered = asyncio.Event()
    resume = asyncio.Event()
    unsubscribe = backend.unsubscribe_track

    async def delayed(bot: BotSession, track_id: str) -> None:
        entered.set()
        await resume.wait()
        await unsubscribe(bot, track_id)

    async with RoomKit() as kit:
        kit.register_channel(channel)
        await _room(kit, channel, backend)
        await backend.simulate_track_published("r1", "alice", TrackKind.VIDEO)
        monkeypatch.setattr(backend, "unsubscribe_track", delayed)
        task = asyncio.create_task(channel.unplug_vision())
        await asyncio.wait_for(entered.wait(), 2)
        visible = channel.info["rooms"]["r1"]["bot_present"]
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        resume.set()
        await asyncio.wait_for(channel.unplug_vision(), 2)
        assert visible
        assert not channel.info["rooms"]["r1"]["bot_present"]
        assert backend.bots == []
        assert not backend.subscriptions
