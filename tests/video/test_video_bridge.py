"""Tests for VideoBridge — session-to-session video forwarding."""

from __future__ import annotations

import asyncio

import pytest

from roomkit import HookExecution, HookTrigger, RoomKit
from roomkit.channels.video import VideoChannel
from roomkit.video.backends.mock import MockVideoBackend
from roomkit.video.base import VideoSession, VideoSessionState
from roomkit.video.bridge import VideoBridge, VideoBridgeConfig
from roomkit.video.pipeline import VideoPipelineConfig
from roomkit.video.recorder import MockVideoRecorder, VideoRecordingConfig
from roomkit.video.video_frame import VideoFrame
from roomkit.video.vision.mock import MockVisionProvider
from tests.channel_tasks import settled


def _frame(data: bytes = b"\x00" * 100, *, keyframe: bool = True) -> VideoFrame:
    """Create a minimal test VideoFrame (keyframe by default for bridge tests)."""
    return VideoFrame(data=data, codec="h264", width=640, height=480, keyframe=keyframe)


class TestVideoBridge:
    """Core VideoBridge tests."""

    async def test_rebinding_in_filter_cannot_forward_to_another_room(self) -> None:
        backend = MockVideoBackend()
        bridge = VideoBridge()
        original = VideoSession("id", "first", "old", "video")
        replacement = VideoSession("id", "second", "new", "video")
        peer = VideoSession("peer", "second", "other", "video")
        bridge.add_session(original, "first", backend)
        bridge.add_session(peer, "second", backend)

        def rebind(source: VideoSession, frame: VideoFrame) -> VideoFrame:
            bridge.remove_session(source.id)
            bridge.add_session(replacement, "second", backend)
            return frame

        bridge.set_frame_filter(rebind)
        bridge.forward(original, _frame(b"private"))
        assert backend.sent_video == []
        bridge.set_frame_filter(None)
        bridge.forward(replacement, _frame(b"public"))
        assert backend.sent_video == [("peer", b"public")]

    async def test_bidirectional_forward(self) -> None:
        """Video flows both ways."""
        backend = MockVideoBackend()
        bridge = VideoBridge()

        s1 = await backend.connect("room-1", "user-1", "video")
        s2 = await backend.connect("room-1", "user-2", "video")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)

        frame_a = _frame(b"\x01" * 100)
        frame_b = _frame(b"\x02" * 100)

        bridge.forward(s1, frame_a)
        bridge.forward(s2, frame_b)
        await asyncio.sleep(0)

        assert len(backend.sent_video) == 2
        # s1 sent frame_a → s2 received it
        assert backend.sent_video[0][0] == s2.id
        assert backend.sent_video[0][1] == frame_a.data
        # s2 sent frame_b → s1 received it
        assert backend.sent_video[1][0] == s1.id
        assert backend.sent_video[1][1] == frame_b.data

    async def test_no_self_forward(self) -> None:
        """A session should never receive its own frame."""
        backend = MockVideoBackend()
        bridge = VideoBridge()

        s1 = await backend.connect("room-1", "user-1", "video")
        bridge.add_session(s1, "room-1", backend)

        bridge.forward(s1, _frame())
        await asyncio.sleep(0)

        assert len(backend.sent_video) == 0

    async def test_room_isolation(self) -> None:
        """Sessions in different rooms don't receive each other's frames."""
        backend = MockVideoBackend()
        bridge = VideoBridge()

        s1 = await backend.connect("room-1", "user-1", "video")
        s2 = await backend.connect("room-2", "user-2", "video")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-2", backend)

        bridge.forward(s1, _frame())
        await asyncio.sleep(0)

        # s2 is in a different room — should not receive
        assert len(backend.sent_video) == 0

    async def test_three_party_forward(self) -> None:
        """With 3 sessions, a frame is forwarded to the other 2."""
        backend = MockVideoBackend()
        bridge = VideoBridge()

        s1 = await backend.connect("room-1", "user-1", "video")
        s2 = await backend.connect("room-1", "user-2", "video")
        s3 = await backend.connect("room-1", "user-3", "video")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)
        bridge.add_session(s3, "room-1", backend)

        bridge.forward(s1, _frame())
        await asyncio.sleep(0)

        assert len(backend.sent_video) == 2
        recipient_ids = {sid for sid, _ in backend.sent_video}
        assert recipient_ids == {s2.id, s3.id}

    async def test_remove_session(self) -> None:
        """Removed sessions don't receive frames."""
        backend = MockVideoBackend()
        bridge = VideoBridge()

        s1 = await backend.connect("room-1", "user-1", "video")
        s2 = await backend.connect("room-1", "user-2", "video")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)
        bridge.remove_session(s2.id)

        bridge.forward(s1, _frame())
        await asyncio.sleep(0)

        assert len(backend.sent_video) == 0

    async def test_max_participants(self) -> None:
        """Adding more than max_participants raises RuntimeError."""
        backend = MockVideoBackend()
        config = VideoBridgeConfig(max_participants=2)
        bridge = VideoBridge(config)

        s1 = await backend.connect("room-1", "user-1", "video")
        s2 = await backend.connect("room-1", "user-2", "video")
        s3 = await backend.connect("room-1", "user-3", "video")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)

        with pytest.raises(RuntimeError, match="max bridge participants"):
            bridge.add_session(s3, "room-1", backend)

    async def test_disabled_bridge(self) -> None:
        """Disabled bridge doesn't forward anything."""
        backend = MockVideoBackend()
        config = VideoBridgeConfig(enabled=False)
        bridge = VideoBridge(config)

        s1 = await backend.connect("room-1", "user-1", "video")
        s2 = await backend.connect("room-1", "user-2", "video")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)

        bridge.forward(s1, _frame())
        await asyncio.sleep(0)

        assert len(backend.sent_video) == 0

    async def test_frame_filter_drops(self) -> None:
        """Frame filter returning None drops the frame."""
        backend = MockVideoBackend()
        bridge = VideoBridge()

        s1 = await backend.connect("room-1", "user-1", "video")
        s2 = await backend.connect("room-1", "user-2", "video")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)

        # Filter drops all frames
        bridge.set_frame_filter(lambda session, frame: None)

        bridge.forward(s1, _frame())
        await asyncio.sleep(0)

        assert len(backend.sent_video) == 0

    async def test_frame_filter_passes(self) -> None:
        """Frame filter returning the frame lets it through."""
        backend = MockVideoBackend()
        bridge = VideoBridge()

        s1 = await backend.connect("room-1", "user-1", "video")
        s2 = await backend.connect("room-1", "user-2", "video")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)

        # Filter passes all frames unchanged
        bridge.set_frame_filter(lambda session, frame: frame)

        bridge.forward(s1, _frame())
        await asyncio.sleep(0)

        assert len(backend.sent_video) == 1

    async def test_frame_processor(self) -> None:
        """Frame processor transforms frames for each target."""
        backend = MockVideoBackend()
        bridge = VideoBridge()

        s1 = await backend.connect("room-1", "user-1", "video")
        s2 = await backend.connect("room-1", "user-2", "video")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)

        # Processor replaces data with marker
        marker = b"\xff" * 100
        bridge.set_frame_processor(
            lambda target, frame: VideoFrame(
                data=marker, codec=frame.codec, width=frame.width, height=frame.height
            )
        )

        bridge.forward(s1, _frame())
        await asyncio.sleep(0)

        assert len(backend.sent_video) == 1
        assert backend.sent_video[0][1] == marker

    async def test_participant_count(self) -> None:
        """get_participant_count returns the correct count."""
        backend = MockVideoBackend()
        bridge = VideoBridge()

        assert bridge.get_participant_count("room-1") == 0

        s1 = await backend.connect("room-1", "user-1", "video")
        bridge.add_session(s1, "room-1", backend)
        assert bridge.get_participant_count("room-1") == 1

        s2 = await backend.connect("room-1", "user-2", "video")
        bridge.add_session(s2, "room-1", backend)
        assert bridge.get_participant_count("room-1") == 2

        bridge.remove_session(s1.id)
        assert bridge.get_participant_count("room-1") == 1

    async def test_get_bridged_sessions(self) -> None:
        """get_bridged_sessions returns correct session/backend pairs."""
        backend = MockVideoBackend()
        bridge = VideoBridge()

        s1 = await backend.connect("room-1", "user-1", "video")
        s2 = await backend.connect("room-1", "user-2", "video")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)

        sessions = bridge.get_bridged_sessions("room-1")
        assert len(sessions) == 2
        session_ids = {s.id for s, _ in sessions}
        assert session_ids == {s1.id, s2.id}

        # Non-existent room returns empty
        assert bridge.get_bridged_sessions("room-x") == []

    async def test_close_clears_all(self) -> None:
        """close() removes all sessions."""
        backend = MockVideoBackend()
        bridge = VideoBridge()

        s1 = await backend.connect("room-1", "user-1", "video")
        bridge.add_session(s1, "room-1", backend)

        bridge.close()

        assert bridge.get_participant_count("room-1") == 0
        assert bridge.get_bridged_sessions("room-1") == []

    async def test_separate_backends(self) -> None:
        """Each session can use a different backend."""
        backend_a = MockVideoBackend()
        backend_b = MockVideoBackend()
        bridge = VideoBridge()

        s1 = await backend_a.connect("room-1", "user-1", "video")
        s2 = await backend_b.connect("room-1", "user-2", "video")

        bridge.add_session(s1, "room-1", backend_a)
        bridge.add_session(s2, "room-1", backend_b)

        bridge.forward(s1, _frame())
        await asyncio.sleep(0)

        # Frame should be sent via backend_b (s2's backend)
        assert len(backend_b.sent_video) == 1
        assert backend_b.sent_video[0][0] == s2.id
        # backend_a should NOT have received it back
        assert len(backend_a.sent_video) == 0

    async def _pair(
        self, bridge: VideoBridge, backend: MockVideoBackend
    ) -> tuple[VideoSession, VideoSession]:
        s1 = await backend.connect("room-1", "user-1", "video")
        s2 = await backend.connect("room-1", "user-2", "video")
        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)
        return s1, s2

    async def test_delta_frames_are_held_until_a_keyframe(self) -> None:
        """A decoder fed deltas from mid-stream renders garbage (RFC §12.8)."""
        backend = MockVideoBackend()
        bridge = VideoBridge()
        s1, _ = await self._pair(bridge, backend)

        bridge.forward(s1, _frame(b"\x01" * 50, keyframe=False))
        await asyncio.sleep(0)

        assert backend.sent_video == []

    async def test_a_keyframe_opens_the_gate_for_the_deltas_behind_it(self) -> None:
        backend = MockVideoBackend()
        bridge = VideoBridge()
        s1, _ = await self._pair(bridge, backend)

        bridge.forward(s1, _frame(keyframe=True))
        bridge.forward(s1, _frame(b"\x01" * 50, keyframe=False))
        await asyncio.sleep(0)

        assert len(backend.sent_video) == 2

    async def test_a_source_that_never_answers_pli_still_gets_through(self) -> None:
        """The gate is bounded, and this is why.

        A source endpoint that does not relay RTCP feedback (a B2BUA, say)
        never sends the keyframe the gate waits for.  Holding deltas forever
        would leave the target black permanently — worse than the briefly
        corrupt picture forwarding them produces.
        """
        backend = MockVideoBackend()
        bridge = VideoBridge(VideoBridgeConfig(keyframe_wait_s=0.01))
        s1, _ = await self._pair(bridge, backend)

        bridge.forward(s1, _frame(b"\x01" * 50, keyframe=False))
        assert backend.sent_video == []  # held, at first

        await asyncio.sleep(0.02)
        bridge.forward(s1, _frame(b"\x02" * 50, keyframe=False))
        bridge.forward(s1, _frame(b"\x03" * 50, keyframe=False))
        await asyncio.sleep(0)

        # Past the deadline the pair stops being gated at all.
        assert len(backend.sent_video) == 2

    async def test_the_gate_can_be_turned_off(self) -> None:
        backend = MockVideoBackend()
        bridge = VideoBridge(VideoBridgeConfig(keyframe_wait_s=0))
        s1, _ = await self._pair(bridge, backend)

        bridge.forward(s1, _frame(b"\x01" * 50, keyframe=False))
        await asyncio.sleep(0)

        assert len(backend.sent_video) == 1

    async def test_each_target_waits_for_its_own_keyframe(self) -> None:
        """A late joiner is gated even though the stream is already flowing."""
        backend = MockVideoBackend()
        bridge = VideoBridge()
        s1, _ = await self._pair(bridge, backend)
        bridge.forward(s1, _frame(keyframe=True))
        await asyncio.sleep(0)
        assert len(backend.sent_video) == 1

        s3 = await backend.connect("room-1", "user-3", "video")
        bridge.add_session(s3, "room-1", backend)

        bridge.forward(s1, _frame(b"\x01" * 50, keyframe=False))
        await asyncio.sleep(0)

        # s2 has its keyframe and receives the delta; s3 does not and waits.
        assert len(backend.sent_video) == 2
        assert s3.id not in [target for target, _ in backend.sent_video]

    async def test_a_joiner_is_served_by_a_keyframe_request_to_every_peer(self) -> None:
        """RFC §12.8.9: when a session joins, the bridge asks each session already
        in the room for a keyframe, and replays none it saw before. With
        ``keyframe_interval_s=0`` no periodic request follows."""

        class _Requests(MockVideoBackend):
            def __init__(self) -> None:
                super().__init__()
                self.keyframe_requests: list[str] = []

            def request_keyframe(self, session: VideoSession) -> None:
                self.keyframe_requests.append(session.participant_id)

        backend = _Requests()
        bridge = VideoBridge(VideoBridgeConfig(keyframe_interval_s=0))
        s1, _ = await self._pair(bridge, backend)
        bridge.forward(s1, _frame(b"\x01" * 50, keyframe=True))
        backend.keyframe_requests.clear()
        backend.sent_video.clear()

        s3 = await backend.connect("room-1", "user-3", "video")
        bridge.add_session(s3, "room-1", backend)
        assert sorted(backend.keyframe_requests) == ["user-1", "user-2"]
        assert backend.sent_video == [], "an earlier keyframe was replayed to the joiner"

        bridge.forward(s1, _frame(b"\x02" * 50, keyframe=False))
        bridge.forward(s1, _frame(b"\x03" * 50, keyframe=True))
        await asyncio.sleep(0)
        assert sorted(backend.keyframe_requests) == ["user-1", "user-2"]
        assert [data for target, data in backend.sent_video if target == s3.id] == [b"\x03" * 50]

    async def test_readd_session_after_remove(self) -> None:
        """A session can be removed and re-added."""
        backend = MockVideoBackend()
        bridge = VideoBridge()

        s1 = await backend.connect("room-1", "user-1", "video")
        s2 = await backend.connect("room-1", "user-2", "video")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)
        bridge.remove_session(s2.id)

        # No target
        bridge.forward(s1, _frame())
        await asyncio.sleep(0)
        assert len(backend.sent_video) == 0

        # Re-add
        bridge.add_session(s2, "room-1", backend)
        bridge.forward(s1, _frame())
        await asyncio.sleep(0)
        assert len(backend.sent_video) == 1

    async def test_a_session_added_to_another_room_leaves_the_first(self) -> None:
        backend = MockVideoBackend()
        bridge = VideoBridge()
        alice = await backend.connect("lobby", "alice", "video")
        carol = await backend.connect("lobby", "carol", "video")
        bob = await backend.connect("meeting", "bob", "video")
        for session in (alice, carol, bob):
            bridge.add_session(session, session.room_id, backend)
        bridge.forward(alice, _frame(b"lobby"))
        bridge.add_session(alice, "meeting", backend)
        bridge.forward(alice, _frame(b"meeting"))
        bridge.add_session(alice, "lobby", backend)
        # What carol missed meanwhile leaves her decoder without a reference.
        bridge.forward(alice, _frame(b"delta", keyframe=False))
        bridge.forward(alice, _frame(b"back"))
        assert backend.sent_video == [
            (carol.id, b"lobby"),
            (bob.id, b"meeting"),
            (carol.id, b"back"),
        ]


class TestVideoBridgeCapacity:
    """A video join past ``max_participants`` is refused before its session is
    bound, and a session the join made is hung up, as a voice join (RFC §12.8.9)."""

    @staticmethod
    async def _full_room() -> tuple[
        RoomKit, VideoChannel, MockVideoBackend, MockVisionProvider, list[str]
    ]:
        backend = MockVideoBackend()
        vision = MockVisionProvider(["a view"])
        video = VideoChannel(
            "camera",
            backend=backend,
            bridge=VideoBridgeConfig(max_participants=2),
            vision=vision,
            vision_interval_ms=0,
        )
        kit = RoomKit()
        kit.register_channel(video)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "camera")
        started: list[str] = []

        @kit.hook(HookTrigger.ON_VIDEO_SESSION_STARTED, execution=HookExecution.ASYNC)
        async def on_started(event: object, ctx: object) -> None:
            started.append(event.participant_id)  # type: ignore[attr-defined]

        await kit.join("r1", "camera", participant_id="alice")
        await kit.join("r1", "camera", participant_id="bob")
        return kit, video, backend, vision, started

    async def test_a_session_joined_past_max_participants_is_not_bound(self) -> None:
        kit, video, backend, vision, started = await self._full_room()
        carol = await backend.connect("r1", "carol", "camera")
        await settled(video)
        analysed = len(vision.calls)

        with pytest.raises(RuntimeError, match="max bridge participants"):
            await kit.join("r1", "camera", session=carol)
        await backend.simulate_video_received(carol, _frame(b"\x01\x02\x03"))
        await backend.simulate_session_ready(carol)
        await settled(video)
        await kit.close()

        assert len(vision.calls) == analysed
        assert sorted(started) == ["alice", "bob"]

    async def test_a_session_the_kit_made_for_a_refused_join_is_hung_up(self) -> None:
        kit, _, backend, _, _ = await self._full_room()

        with pytest.raises(RuntimeError, match="max bridge participants"):
            await kit.join("r1", "camera", participant_id="carol")

        carol = next(s for s in backend.list_sessions("r1") if s.participant_id == "carol")
        assert carol.state == VideoSessionState.ENDED
        await kit.close()

    async def test_a_hang_up_that_fails_leaves_the_refusal_to_the_caller(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        kit, _, backend, _, _ = await self._full_room()

        async def broken_disconnect(session: object) -> None:
            raise ConnectionError("transport gone")

        monkeypatch.setattr(backend, "disconnect", broken_disconnect)
        with pytest.raises(RuntimeError, match="max bridge participants"):
            await kit.join("r1", "camera", participant_id="carol")
        await kit.close()

    async def test_a_session_refused_once_is_reported_started_when_a_later_join_binds_it(
        self,
    ) -> None:
        kit, video, backend, _, started = await self._full_room()
        carol = await backend.connect("r1", "carol", "camera")
        with pytest.raises(RuntimeError, match="max bridge participants"):
            await kit.join("r1", "camera", session=carol)
        alice = next(s for s in backend.list_sessions("r1") if s.participant_id == "alice")
        await kit.leave(alice)

        await kit.join("r1", "camera", session=carol)
        await settled(video)
        await kit.close()

        assert sorted(started) == ["alice", "bob", "carol"]

    async def test_a_session_whose_recording_is_refused_leaves_its_bridge_seat_free(
        self,
    ) -> None:
        class _RefusingBob(MockVideoRecorder):
            def start(self, session: VideoSession, config: VideoRecordingConfig) -> object:
                if session.participant_id == "bob":
                    raise ValueError("bob's recording refused")
                return super().start(session, config)

        backend = MockVideoBackend()
        video = VideoChannel(
            "camera",
            backend=backend,
            bridge=VideoBridgeConfig(max_participants=2),
            pipeline=VideoPipelineConfig(
                recorder=_RefusingBob(), recording_config=VideoRecordingConfig()
            ),
        )
        kit = RoomKit()
        kit.register_channel(video)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "camera")
        await kit.join("r1", "camera", participant_id="alice")
        with pytest.raises(ValueError, match="refused"):
            await kit.join("r1", "camera", participant_id="bob")

        await kit.join("r1", "camera", participant_id="carol")
        await kit.close()
