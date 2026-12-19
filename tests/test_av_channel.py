"""Tests for AudioVideoChannel — combined audio+video channel."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from roomkit import (
    AudioVideoChannel,
    ChannelType,
    HookExecution,
    HookResult,
    HookTrigger,
    RoomKit,
    VideoChannel,
    VoiceChannel,
    _clock,
)
from roomkit.models.channel import ChannelBinding
from roomkit.models.enums import ChannelMediaType
from roomkit.recorder.base import (
    ChannelRecordingConfig,
    MediaRecordingConfig,
    RoomRecorderBinding,
)
from roomkit.recorder.mock import MockMediaRecorder
from roomkit.video.avatar.mock import MockAvatarProvider
from roomkit.video.backends.av import AudioVideoBackend, CallVideoBackend
from roomkit.video.base import VideoSession, VideoSessionState
from roomkit.video.bridge import VideoBridgeConfig
from roomkit.video.pipeline.encoder.base import VideoEncoderProvider
from roomkit.video.video_frame import VideoFrame
from roomkit.voice.backends.mock import MockVoiceBackend
from roomkit.voice.base import VoiceSession, VoiceSessionState
from roomkit.voice.bridge import AudioBridgeConfig
from roomkit.voice.pipeline import AudioPipelineConfig
from roomkit.voice.stt.mock import MockSTTProvider
from roomkit.voice.tts.mock import MockTTSProvider
from tests.channel_tasks import settled
from tests.media_clock import SetClock


def _make_av_backend() -> MagicMock:
    """Build a mock that quacks like a combined A/V backend: a voice backend
    whose calls' video is its ``video`` facet."""
    from roomkit.video.backends.av import AudioVideoBackend

    backend = MagicMock()
    backend.__class__ = type("MockAVBackend", (AudioVideoBackend,), {})
    backend.name = "mock-av"
    backend.auto_connect = False
    backend.capabilities = MagicMock(return_value=0)
    backend.feeds_aec_reference = False
    backend.supports_playback_callback = False
    backend.close = AsyncMock()

    # Track registered callbacks
    backend._video_received_cb = None
    backend._video_taps = []

    def on_video_received(cb):
        backend._video_received_cb = cb

    def add_video_tap(cb):
        backend._video_taps.append(cb)

    backend.video.on_video_received = on_video_received
    backend.video.add_video_tap = add_video_tap

    # Default: no call, no video session
    backend.get_session.return_value = None
    backend.video.get_session.return_value = None
    return backend


def _make_video_session(session_id: str = "session-1") -> VideoSession:
    return VideoSession(
        id=session_id,
        room_id="room-1",
        participant_id="user-1",
        channel_id="voice",
        state=VideoSessionState.ACTIVE,
    )


def _make_voice_session(session_id: str = "session-1") -> VoiceSession:
    return VoiceSession(
        id=session_id,
        room_id="room-1",
        participant_id="user-1",
        channel_id="voice",
        state=VoiceSessionState.ACTIVE,
    )


def _make_video_frame(timestamp_ms: float | None = 0.0) -> VideoFrame:
    return VideoFrame(
        data=b"\x00" * 100,
        codec="h264",
        timestamp_ms=timestamp_ms,
        sequence=1,
        keyframe=True,
    )


class TestAudioVideoChannel:
    def test_register_av_channel(self) -> None:
        """AudioVideoChannel registers with correct channel_type."""
        kit = RoomKit()
        backend = _make_av_backend()
        av = AudioVideoChannel(
            "av",
            stt=MockSTTProvider(),
            tts=MockTTSProvider(),
            backend=backend,
            pipeline=AudioPipelineConfig(),
        )
        kit.register_channel(av)

        assert av.channel_type == ChannelType.AUDIO_VIDEO

    def test_capabilities_audio_and_video(self) -> None:
        """capabilities() reports both audio and video support."""
        backend = _make_av_backend()
        av = AudioVideoChannel(
            "av",
            stt=MockSTTProvider(),
            tts=MockTTSProvider(),
            backend=backend,
            pipeline=AudioPipelineConfig(),
        )
        caps = av.capabilities()
        # RFC §6.3: it takes text in and speaks it, as a voice channel does.
        assert set(caps.media_types) == {
            ChannelMediaType.AUDIO,
            ChannelMediaType.VIDEO,
            ChannelMediaType.TEXT,
        }
        assert caps.supports_audio is True
        assert caps.supports_video is True

    def test_video_frames_delivered_to_taps(self) -> None:
        """Video frames from the backend are delivered to registered taps."""
        backend = _make_av_backend()
        av = AudioVideoChannel(
            "av",
            stt=MockSTTProvider(),
            tts=MockTTSProvider(),
            backend=backend,
            pipeline=AudioPipelineConfig(),
        )

        # Bind session so frames are routed
        session = _make_voice_session()
        binding = ChannelBinding(
            room_id="room-1",
            channel_id="av",
            channel_type=ChannelType.AUDIO_VIDEO,
        )
        av.bind_session(session, "room-1", binding)

        # Add a tap
        received_frames: list[VideoFrame] = []
        av.add_video_media_tap(lambda sess, frame: received_frames.append(frame))

        # Simulate a video frame from the backend
        video_session = _make_video_session()
        frame = _make_video_frame()
        # Call the callback that was registered on the backend
        assert backend._video_received_cb is not None
        backend._video_received_cb(video_session, frame)

        assert len(received_frames) == 1
        assert received_frames[0] is frame

    @pytest.mark.parametrize("timed_by", ["frame", "clock"])
    def test_vision_analysis_throttled(self, timed_by: str) -> None:
        """Vision analysis is throttled by vision_interval_ms, on the frames'
        timestamps, or on the media clock for frames that carry none."""
        backend = _make_av_backend()
        mock_vision = MagicMock()
        mock_vision.name = "mock-vision"

        av = AudioVideoChannel(
            "av",
            stt=MockSTTProvider(),
            tts=MockTTSProvider(),
            backend=backend,
            pipeline=AudioPipelineConfig(),
            vision=mock_vision,
            vision_interval_ms=1000,
        )

        session = _make_voice_session()
        binding = ChannelBinding(
            room_id="room-1",
            channel_id="av",
            channel_type=ChannelType.AUDIO_VIDEO,
        )
        av.bind_session(session, "room-1", binding)

        video_session = _make_video_session()
        cb = backend._video_received_cb
        assert cb is not None

        clock = SetClock()
        with _clock.installed(clock):
            for at_ms in (0, 500, 1100):
                # 0: analysed; 500: within the interval, not; 1100: analysed.
                clock.now = at_ms / 1000
                stamp = at_ms if timed_by == "frame" else None
                cb(video_session, _make_video_frame(timestamp_ms=stamp))

        # Check last_vision_ts was updated for frames 1 and 3
        assert av._last_vision_ts[video_session.id] == pytest.approx(1100)

    def test_info_includes_vision(self) -> None:
        """info property includes vision fields."""
        backend = _make_av_backend()
        mock_vision = MagicMock()
        mock_vision.name = "test-vision"

        av = AudioVideoChannel(
            "av",
            stt=MockSTTProvider(),
            tts=MockTTSProvider(),
            backend=backend,
            pipeline=AudioPipelineConfig(),
            vision=mock_vision,
        )

        info = av.info
        assert info["vision"] == "test-vision"
        assert "vision_interval_ms" in info

    async def test_close_cleans_video_state(self) -> None:
        """close() clears video-specific state."""
        backend = _make_av_backend()
        mock_vision = MagicMock()
        mock_vision.name = "mock-vision"
        mock_vision.close = AsyncMock()

        av = AudioVideoChannel(
            "av",
            stt=MockSTTProvider(),
            tts=MockTTSProvider(),
            backend=backend,
            pipeline=AudioPipelineConfig(),
            vision=mock_vision,
        )
        av.add_video_media_tap(lambda s, f: None)
        av._last_vision_results["s1"] = MagicMock()

        await av.close()

        assert len(av._video_media_taps) == 0
        assert len(av._last_vision_results) == 0
        mock_vision.close.assert_called_once()


class TestAVRecordingWiring:
    async def test_bind_wires_audio_and_video(self) -> None:
        """bind_voice_session on AudioVideoChannel wires both audio and video tracks."""
        kit = RoomKit()
        recorder = MockMediaRecorder()
        binding = RoomRecorderBinding(
            recorder=recorder,
            config=MediaRecordingConfig(),
        )

        backend = _make_av_backend()
        video_session = _make_video_session()
        backend.video.get_session.return_value = video_session

        av = AudioVideoChannel(
            "voice",
            stt=MockSTTProvider(),
            tts=MockTTSProvider(),
            backend=backend,
            pipeline=AudioPipelineConfig(),
            recording=ChannelRecordingConfig(audio=True, video=True),
        )
        kit.register_channel(av)

        await kit.create_room(room_id="room-1", recorders=[binding])
        await kit.attach_channel("room-1", "voice")

        session = _make_voice_session()
        await kit.bind_voice_session(session, "room-1", "voice")

        track_ids = [t.id for t in recorder.tracks]
        assert "audio:session-1" in track_ids
        assert "video:session-1" in track_ids

        # Verify video tap was added on the channel (not the backend)
        assert len(av._video_media_taps) > 0
        # Backend's add_video_tap should NOT be called
        assert len(backend._video_taps) == 0


class _CallVideo(CallVideoBackend):
    """The video of the calls of :class:`_CallsWithVideo`: it records each
    frame it is sent with the thread that sent it."""

    def __init__(self, owner: AudioVideoBackend) -> None:
        super().__init__(owner)
        self.sent: list[tuple[str, VideoFrame]] = []
        self.threads: list[int] = []
        self.first_sent = threading.Event()

    def _record(self, session_id: str, frame: VideoFrame) -> None:
        self.sent.append((session_id, frame))
        self.threads.append(threading.get_ident())
        self.first_sent.set()

    async def send_video(self, session: VideoSession, video: Any) -> None:
        raise AssertionError("the avatar's frames go out one at a time")

    def send_video_sync(self, session: VideoSession, frame: VideoFrame) -> None:
        self._record(session.id, frame)


class _AsyncOnlyCallVideo(_CallVideo):
    """A facet that keeps VideoBackend's own ``send_video_sync``, which hands
    the frame's bytes to ``send_video`` on the running loop."""

    async def send_video(self, session: VideoSession, video: Any) -> None:
        self._record(session.id, VideoFrame(data=video))

    send_video_sync = CallVideoBackend.send_video_sync


class _CallsWithVideo(MockVoiceBackend, AudioVideoBackend):
    """A combined backend written on the contract: each call it connects
    carries video, live at once, served by its ``video`` facet, but those of
    *without_video*."""

    def __init__(
        self, video: type[_CallVideo] = _CallVideo, without_video: frozenset[str] = frozenset()
    ) -> None:
        super().__init__()
        self._video = video(self)
        self._without_video = without_video

    @property
    def video(self) -> _CallVideo:
        return self._video

    async def connect(
        self,
        room_id: str,
        participant_id: str,
        channel_id: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> VoiceSession:
        call = await super().connect(room_id, participant_id, channel_id, metadata=metadata)
        if participant_id not in self._without_video:
            self._video._started(
                VideoSession(
                    id=call.id,
                    room_id=room_id,
                    participant_id=participant_id,
                    channel_id=channel_id,
                    state=VideoSessionState.ACTIVE,
                )
            )
        return call


async def test_a_retired_video_session_cannot_hang_up_a_new_call_with_the_same_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _CallsWithVideo()
    # A transport may recycle the call identifier after hangup.
    monkeypatch.setattr("roomkit.voice.backends.mock.uuid4", lambda: MagicMock(hex="reused"))
    call = await backend.connect("room", "alice", "phone")
    old = backend.video.get_session(call.id)
    assert old is not None
    backend.video._ended(call.id)
    await backend.disconnect(call)
    current = await backend.connect("room", "bob", "phone")
    await backend.video.disconnect(old)
    assert backend.get_session(current.id) is current
    video = backend.video.get_session(current.id)
    assert video is not None
    await backend.video.disconnect(video)
    ended = backend.get_session(current.id)
    assert ended is not None and ended.state is VoiceSessionState.ENDED
    await backend.close()


async def test_old_video_cannot_hang_up_a_new_audio_only_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _CallsWithVideo(without_video=frozenset(["bob"]))
    monkeypatch.setattr("roomkit.voice.backends.mock.uuid4", lambda: MagicMock(hex="reused"))
    first = await backend.connect("room", "alice", "phone")
    old = backend.video.get_session(first.id)
    assert old is not None
    # The transport reuses the id before reporting the old video ended.
    await backend.disconnect(first)
    current = await backend.connect("room", "bob", "phone")
    await backend.video.disconnect(old)
    assert backend.get_session(current.id) is current
    await backend.close()


async def test_hangup_preserves_a_replacement_added_during_disconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _CallsWithVideo()
    monkeypatch.setattr("roomkit.voice.backends.mock.uuid4", lambda: MagicMock(hex="reused"))
    first = await backend.connect("room", "alice", "phone")
    old = backend.video.get_session(first.id)
    assert old is not None
    disconnect = backend.disconnect

    async def replace_call(call: VoiceSession) -> None:
        await disconnect(call)
        await backend.connect("room", "bob", "phone")

    monkeypatch.setattr(backend, "disconnect", replace_call)
    await backend.video.disconnect(old)
    current = backend.video.get_session(first.id)
    assert current is not None and current.participant_id == "bob"
    await backend.close()


@pytest.mark.parametrize("combined", [True, False])
async def test_reusing_a_call_id_never_records_the_next_room(
    monkeypatch: pytest.MonkeyPatch,
    combined: bool,
) -> None:
    from roomkit.voice.audio_frame import AudioFrame

    kit = RoomKit()
    backend = _CallsWithVideo()
    monkeypatch.setattr("roomkit.voice.backends.mock.uuid4", lambda: MagicMock(hex="reused"))
    channel_type = AudioVideoChannel if combined else VoiceChannel
    channel = channel_type("phone", backend=backend, pipeline=AudioPipelineConfig())
    kit.register_channel(channel)
    first, second = MockMediaRecorder(), MockMediaRecorder()
    for room, recorder in (("room-a", first), ("room-b", second)):
        binding = RoomRecorderBinding(recorder=recorder, config=MediaRecordingConfig())
        await kit.create_room(room_id=room, recorders=[binding])
        await kit.attach_channel(room, "phone")

    alice = await kit.join("room-a", "phone", participant_id="alice")
    backend.video._ended(alice.id)
    await kit.leave(alice)
    bob = await kit.join("room-b", "phone", participant_id="bob")
    assert bob.id == alice.id
    await backend.simulate_client_disconnected(alice)
    await kit.leave(alice)
    assert backend.get_session(bob.id) is bob
    backend.video._deliver(bob.id, _make_video_frame())
    await backend.simulate_audio_received(bob, AudioFrame(data=b"\x01\x00" * 160))
    await settled(channel)
    assert {chunk.track_id for chunk in second.chunks} == {f"audio:{bob.id}", f"video:{bob.id}"}
    assert first.chunks == []
    await backend.simulate_client_disconnected(bob)
    assert first.tracks == [] and second.tracks == []
    await kit.close()


async def test_repeated_ready_reports_the_call_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("roomkit.voice.backends.mock.uuid4", lambda: MagicMock(hex="reused"))
    kit = RoomKit()
    backend = _CallsWithVideo()
    channel = AudioVideoChannel("phone", backend=backend)
    kit.register_channel(channel)
    await kit.create_room(room_id="room")
    await kit.attach_channel("room", "phone")
    started: list[VoiceSession] = []

    @kit.hook(HookTrigger.ON_SESSION_STARTED, execution=HookExecution.ASYNC)
    async def record(event: Any, ctx: Any) -> None:
        started.append(event.session)

    call = await kit.join("room", "phone", participant_id="alice")
    await backend.simulate_session_ready(call)
    await settled(channel)
    assert started == [call]
    backend.video._ended(call.id)
    await kit.leave(call)
    incoming = await backend.connect("room", "bob", "phone")
    await backend.simulate_session_ready(call)
    await kit.join("room", "phone", session=incoming)
    await settled(channel)
    assert started == [call, incoming]
    await kit.close()


async def test_a_call_video_joins_and_leaves_a_video_channel_on_the_facet() -> None:
    # VideoChannel("cam", backend=backend.video): the facet's session carries
    # its call's channel and room, not the video channel's. Its join was
    # refused as a mismatch, and its leave() went to the call's channel,
    # which left it bound to the video channel.
    kit = RoomKit()
    backend = _CallsWithVideo()
    cam = VideoChannel("cam", backend=backend.video)
    phone = VoiceChannel("phone", backend=backend)
    kit.register_channel(phone)
    kit.register_channel(cam)
    await kit.create_room(room_id="room")
    await kit.attach_channel("room", "phone")
    await kit.attach_channel("room", "cam")
    seen: list[bytes] = []
    cam.add_media_tap(lambda session, frame: seen.append(frame.data))
    try:
        # The transport answered the call before the app chose its room.
        call = await backend.connect("lobby", "alice", "phone")
        await kit.join("room", "phone", session=call)
        video = backend.video.get_session(call.id)
        assert video is not None
        await kit.join("room", "cam", session=video)
        backend.video._deliver(call.id, VideoFrame(data=b"live"))
        await kit.leave(video)
        backend.video._deliver(call.id, VideoFrame(data=b"after"))
        assert seen == [b"live"]
        assert cam.resolve_trace_room(call.id) is None
        assert phone.resolve_trace_room(call.id) is None
        assert backend.video.get_session(call.id) is None
        await kit.leave(video)
        assert sum(c.method == "disconnect" for c in backend.calls) == 1
        # The facet's disconnect ends its call (RFC §12.8.3).
        ended = backend.get_session(call.id)
        assert ended is not None and ended.state is VoiceSessionState.ENDED
    finally:
        await kit.close()


class _NalEncoder(VideoEncoderProvider):
    """An encoder that encodes every frame as the same NAL units."""

    def __init__(self, nals: list[bytes]) -> None:
        self.nals = nals

    @property
    def name(self) -> str:
        return "nal"

    def encode(self, frame: VideoFrame) -> list[bytes]:
        return list(self.nals)

    def flush(self) -> list[bytes]:
        return []


class TestAvatarVideoGoesThroughTheCallsVideo:
    """RFC §12.8.8: the avatar's encoded frames are sent through the video
    backend, the call's ``video`` facet, whatever transport serves it."""

    @staticmethod
    async def _room(
        backend: _CallsWithVideo, nals: list[bytes]
    ) -> tuple[RoomKit, AudioVideoChannel]:
        avatar = MockAvatarProvider(idle_color=None)
        await avatar.start(b"", width=1, height=1)
        av = AudioVideoChannel(
            "av",
            backend=backend,
            tts=MockTTSProvider(),
            avatar=avatar,
            avatar_encoder=_NalEncoder(nals),
        )
        kit = RoomKit()
        kit.register_channel(av)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "av")
        return kit, av

    @pytest.mark.parametrize(
        ("nals", "sent", "keyframe"),
        [
            ([b"\x41\x9a"], b"\x41\x9a", False),
            (
                [b"\x67\x42", b"\x65\x88"],
                b"\x00\x00\x00\x01\x67\x42\x00\x00\x00\x01\x65\x88",
                True,
            ),
        ],
        ids=["one NAL unit, as it is", "several, in Annex B form"],
    )
    async def test_an_avatar_frame_is_sent_to_the_call_as_one_encoded_frame(
        self, nals: list[bytes], sent: bytes, keyframe: bool
    ) -> None:
        backend = _CallsWithVideo()
        kit, av = await self._room(backend, nals)
        session = await kit.join("r1", "av", participant_id="alice")

        await av.say(session, "Hello there")
        assert await asyncio.to_thread(backend.video.first_sent.wait, 2.0)
        await kit.close()

        session_id, frame = backend.video.sent[0]
        assert session_id == session.id
        assert (frame.data, frame.keyframe) == (sent, keyframe)

    @pytest.mark.parametrize(
        "facet", [_CallVideo, _AsyncOnlyCallVideo], ids=["its own sync send", "the default one"]
    )
    async def test_an_avatar_frame_is_sent_on_the_event_loop(
        self, facet: type[_CallVideo]
    ) -> None:
        backend = _CallsWithVideo(facet)
        kit, av = await self._room(backend, [b"\x41\x9a"])
        session = await kit.join("r1", "av", participant_id="alice")

        await av.say(session, "Hello there")
        assert await asyncio.to_thread(backend.video.first_sent.wait, 2.0)
        await kit.close()

        assert backend.video.sent[0][1].data == b"\x41\x9a"
        assert backend.video.threads[0] == threading.get_ident()

    async def test_each_call_s_avatar_frames_run_on_a_clock_of_its_own(self) -> None:
        backend = _CallsWithVideo()
        kit, av = await self._room(backend, [b"\x41\x9a"])
        alice = await kit.join("r1", "av", participant_id="alice")
        bob = await kit.join("r1", "av", participant_id="bob")

        await av.say(alice, "Hello there")
        assert await asyncio.to_thread(backend.video.first_sent.wait, 2.0)
        backend.video.first_sent.clear()
        await av.say(bob, "Hello there")
        assert await asyncio.to_thread(backend.video.first_sent.wait, 2.0)
        await kit.close()

        first = {sid: frame for sid, frame in reversed(backend.video.sent)}
        step = 1000.0 / MockAvatarProvider().fps
        assert first[alice.id].timestamp_ms == first[bob.id].timestamp_ms == step

    async def test_a_call_s_avatar_goes_on_in_the_room_it_moves_to(self) -> None:
        backend = _CallsWithVideo()
        kit, av = await self._room(backend, [b"\x41\x9a"])
        await kit.create_room(room_id="r2")
        await kit.attach_channel("r2", "av")
        call = await kit.join("r1", "av", participant_id="alice")
        await av.say(call, "Hello there")
        assert await asyncio.to_thread(backend.video.first_sent.wait, 2.0)
        await kit.join("r2", "av", session=call)
        backend.video.first_sent.clear()
        await av.say(call, "Hello there")
        assert await asyncio.to_thread(backend.video.first_sent.wait, 2.0)
        await kit.close()

        clock = [frame.timestamp_ms for _, frame in backend.video.sent]
        assert len(clock) > 1 and clock == sorted(set(clock))

    async def test_reusing_a_track_id_cannot_inherit_a_pending_frame_count(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        encoding, resume = threading.Event(), threading.Event()
        encode = _NalEncoder.encode

        def blocking_encode(encoder: _NalEncoder, frame: VideoFrame) -> list[bytes]:
            encoding.set()
            assert resume.wait(3.0)
            return encode(encoder, frame)

        monkeypatch.setattr(_NalEncoder, "encode", blocking_encode)
        monkeypatch.setattr("roomkit.voice.backends.mock.uuid4", lambda: MagicMock(hex="reused"))
        backend = _CallsWithVideo()
        kit, av = await self._room(backend, [b"A"])
        try:
            alice = await kit.join("r1", "av", participant_id="alice")
            await av.say(alice, "First")
            assert await asyncio.to_thread(encoding.wait, 2.0)
            backend.video._ended(alice.id)
            await kit.leave(alice)
            bob = await kit.join("r1", "av", participant_id="bob")
            assert alice.id == bob.id
            resume.set()
            await av.say(bob, "Second")
            assert await asyncio.to_thread(backend.video.first_sent.wait, 2.0)
            assert backend.video.sent[0][1].sequence == 1
        finally:
            resume.set()
            await kit.close()


class TestAVVideoBridgeCapacity:
    """RFC §12.8.9: a call whose video the full video bridge has no room for is
    refused before it is bound, as a voice join past the audio bridge's."""

    async def test_a_call_past_the_video_bridge_s_max_participants_is_not_bound(self) -> None:
        backend = _CallsWithVideo()
        av = AudioVideoChannel(
            "av",
            backend=backend,
            tts=MockTTSProvider(),
            video_bridge=VideoBridgeConfig(max_participants=1),
        )
        kit = RoomKit()
        kit.register_channel(av)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "av")
        started: list[str] = []

        @kit.hook(HookTrigger.ON_SESSION_STARTED, execution=HookExecution.ASYNC)
        async def on_started(event: object, ctx: object) -> None:
            started.append(event.participant_id)  # type: ignore[attr-defined]

        await kit.join("r1", "av", participant_id="alice")
        with pytest.raises(RuntimeError, match="max bridge participants"):
            await kit.join("r1", "av", participant_id="bob")
        bob = next(s for s in backend.list_sessions("r1") if s.participant_id == "bob")
        await backend.simulate_session_ready(bob)
        await settled(av)
        await kit.close()

        assert started == ["alice"]
        assert bob.state == VoiceSessionState.ENDED

    async def test_a_call_the_audio_bridge_refuses_leaves_its_video_bridge_seat_free(
        self,
    ) -> None:
        backend = _CallsWithVideo(without_video=frozenset({"bob"}))
        av = AudioVideoChannel(
            "av",
            backend=backend,
            tts=MockTTSProvider(),
            bridge=AudioBridgeConfig(max_participants=2),
            video_bridge=VideoBridgeConfig(max_participants=2),
        )
        kit = RoomKit()
        kit.register_channel(av)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "av")
        await kit.join("r1", "av", participant_id="alice")
        bob = await kit.join("r1", "av", participant_id="bob")
        with pytest.raises(RuntimeError, match="max bridge participants"):
            await kit.join("r1", "av", participant_id="carol")
        await kit.leave(bob)

        await kit.join("r1", "av", participant_id="dave")
        await kit.close()


class _CallbackAvatar(MockAvatarProvider):
    def __init__(self) -> None:
        super().__init__(idle_color=None)
        self.ready = threading.Event()
        self.fed: list[bytes] = []

    @property
    def is_async(self) -> bool:
        return True

    def on_video(self, callback: Callable[[VideoFrame], Any]) -> None:
        self.show = callback

    def feed_audio(self, pcm_data: bytes, sample_rate: int = 16000) -> list[VideoFrame]:
        self.fed.append(pcm_data)
        self.ready.set()
        return []


async def test_async_avatar_remains_with_one_call_across_rooms_and_hangup(
    caplog: pytest.LogCaptureFixture,
) -> None:
    kit = RoomKit()
    avatar = _CallbackAvatar()
    await avatar.start(b"", width=1, height=1)
    backend = _CallsWithVideo()
    channel = AudioVideoChannel(
        "av",
        backend=backend,
        tts=MockTTSProvider(),
        avatar=avatar,
        avatar_encoder=_NalEncoder([b"A"]),
    )
    kit.register_channel(channel)
    try:
        for room in ("first", "other"):
            await kit.create_room(room_id=room)
            await kit.attach_channel(room, "av")
        first = await kit.join("first", "av", participant_id="alice")
        second = await kit.join("other", "av", participant_id="bob")
        await channel.say(first, "Hello")
        assert await asyncio.to_thread(avatar.ready.wait, 1.0)
        await channel.say(second, "Other room")
        frame = VideoFrame(data=b"RGB", width=1, height=1, codec="raw_rgb24")
        await asyncio.to_thread(avatar.show, frame)
        assert await asyncio.to_thread(backend.video.first_sent.wait, 1.0)
        assert [sid for sid, _ in backend.video.sent] == [first.id]
        await kit.leave(first)
        third = await kit.join("first", "av", participant_id="carol")
        await channel.say(third, "New call")
        await asyncio.to_thread(avatar.show, frame)
        assert [sid for sid, _ in backend.video.sent] == [first.id]
        assert [sid for sid, _ in backend.sent_audio] == [first.id, second.id, third.id]
        assert avatar.fed == [backend.sent_audio[0][1]]
        without = [r for r in caplog.records if "goes without the avatar" in r.getMessage()]
        assert len(without) == 2
    finally:
        await kit.close()


async def test_async_avatar_cannot_be_rebound_by_a_second_channel() -> None:
    avatar = _CallbackAvatar()
    await avatar.start(b"", width=1, height=1)
    async with RoomKit() as kit:
        one = _CallsWithVideo(without_video=frozenset({"audio"}))
        two = _CallsWithVideo()
        first, second = [
            AudioVideoChannel(
                name,
                backend=backend,
                tts=MockTTSProvider(),
                avatar=avatar,
                avatar_encoder=_NalEncoder([b"A"]),
            )
            for name, backend in (("one", one), ("two", two))
        ]
        await kit.create_room(room_id="room")
        for channel in (first, second):
            kit.register_channel(channel)
            await kit.attach_channel("room", channel.channel_id)
        await kit.join("room", "one", participant_id="audio")
        owner = await kit.join("room", "one", participant_id="alice")
        other = await kit.join("room", "two", participant_id="bob")
        await second.say(other, "Other channel")
        await first.say(owner, "Hello")
        assert await asyncio.to_thread(avatar.ready.wait, 1.0)
        avatar.show(VideoFrame(data=b"RGB", width=1, height=1, codec="raw_rgb24"))
        assert await asyncio.to_thread(one.video.first_sent.wait, 1.0)
        assert [sid for sid, _ in one.video.sent] == [owner.id]
        assert not two.video.sent
        assert avatar.fed == [one.sent_audio[0][1]]
        assert two.sent_audio[0][0] == other.id


@pytest.mark.parametrize("replace_track", [True, False])
async def test_late_avatar_frame_cannot_escape_the_bound_track(replace_track: bool) -> None:
    kit = RoomKit()
    avatar = _CallbackAvatar()
    await avatar.start(b"", width=1, height=1)
    backend = _CallsWithVideo()
    channel = AudioVideoChannel(
        "av",
        backend=backend,
        tts=MockTTSProvider(),
        avatar=avatar,
        avatar_encoder=_NalEncoder([b"A"]),
    )
    kit.register_channel(channel)
    try:
        await kit.create_room(room_id="room")
        await kit.attach_channel("room", "av")
        call = await kit.join("room", "av", participant_id="alice")
        await channel.say(call, "Hello")
        assert await asyncio.to_thread(avatar.ready.wait, 1.0)
        frame = VideoFrame(data=b"RGB", width=1, height=1, codec="raw_rgb24")
        if replace_track:
            # The video transport may recycle its id before voice disconnects.
            backend.video._ended(call.id)
            backend.video._started(
                VideoSession(
                    id=call.id,
                    room_id="other",
                    participant_id="bob",
                    channel_id="av",
                    state=VideoSessionState.ACTIVE,
                )
            )
            avatar.show(frame)
        else:
            # Encoding queued the send on this loop just before unbinding.
            avatar.show(frame)
            channel.unbind_session(call)
        await asyncio.sleep(0)
        assert not backend.video.sent
    finally:
        await kit.close()


async def test_call_video_recording_needs_a_track_and_stops_once_on_close() -> None:
    from roomkit.video import (
        MockVideoRecorder,
        VideoRecordingConfig,
        VideoRecordingHandle,
        VideoRecordingResult,
    )
    from roomkit.video.pipeline import VideoPipelineConfig

    stopped: list[str] = []

    class Recorder(MockVideoRecorder):
        def stop(self, handle: VideoRecordingHandle) -> VideoRecordingResult:
            stopped.append(handle.session_id)
            return super().stop(handle)

    recorder = Recorder()
    backend = _CallsWithVideo(without_video=frozenset({"bob"}))
    channel = AudioVideoChannel(
        "av",
        backend=backend,
        video_pipeline=VideoPipelineConfig(
            recorder=recorder, recording_config=VideoRecordingConfig()
        ),
    )
    kit = RoomKit()
    kit.register_channel(channel)
    room = await kit.create_room()
    await kit.attach_channel(room.id, "av")
    call = await kit.join(room.id, "av", participant_id="alice")
    await kit.join(room.id, "av", participant_id="bob")
    binding = ChannelBinding(
        room_id=room.id, channel_id="av", channel_type=ChannelType.AUDIO_VIDEO
    )
    with pytest.raises(RuntimeError, match="already bound"):
        channel.bind_session(call, room.id, binding)
    assert not stopped
    backend.video._deliver(call.id, _make_video_frame())
    await kit.close()
    [entry] = recorder.recordings.values()
    assert len(entry.frames) == 1
    assert stopped == [call.id]


class _VideoFirst(_CallsWithVideo):
    """Reports a call's video live before the call itself."""

    def __init__(self) -> None:
        super().__init__()
        self.on_session_ready(self._open_video)

    def _open_video(self, call: VoiceSession) -> None:
        self._video._started(_track_of(call))

    connect = MockVoiceBackend.connect


class _Silent(_CallsWithVideo):
    """Reports neither a call nor its video live."""

    async def connect(self, *args: Any, **kwargs: Any) -> VoiceSession:
        self._session_ready_callbacks.clear()
        call = await MockVoiceBackend.connect(self, *args, **kwargs)
        self._video._add(_track_of(call))
        return call


def _track_of(call: VoiceSession) -> VideoSession:
    return VideoSession(
        id=call.id,
        room_id=call.room_id,
        participant_id=call.participant_id,
        channel_id=call.channel_id,
        state=VideoSessionState.ACTIVE,
    )


@pytest.mark.parametrize("by_kit", [True, False])
@pytest.mark.parametrize("transport", [_CallsWithVideo, _VideoFirst, _Silent])
async def test_a_call_that_ended_lets_go_of_its_room_to_the_next_of_its_id(
    monkeypatch: pytest.MonkeyPatch, transport: type[_CallsWithVideo], by_kit: bool
) -> None:
    """The host hung it up through the backend, and the transport never says
    that its video is over either."""
    from roomkit.video import MockVideoRecorder, VideoRecordingConfig
    from roomkit.video.pipeline import VideoPipelineConfig

    ids = iter([MagicMock(hex=hex_id) for hex_id in ("reused", "carol", "reused")])
    monkeypatch.setattr("roomkit.voice.backends.mock.uuid4", lambda: next(ids))
    backend, recorder = transport(), MockVideoRecorder()
    channel = AudioVideoChannel(
        "av",
        backend=backend,
        video_bridge=True,
        video_pipeline=VideoPipelineConfig(
            recorder=recorder, recording_config=VideoRecordingConfig()
        ),
    )
    kit = RoomKit()
    kit.register_channel(channel)
    started: list[tuple[str, str]] = []
    ended: list[tuple[str, str]] = []
    for trigger, reports in (
        (HookTrigger.ON_VIDEO_SESSION_STARTED, started),
        (HookTrigger.ON_VIDEO_SESSION_ENDED, ended),
    ):

        async def record(event: Any, ctx: Any, reports: Any = reports) -> None:
            reports.append((event.room_id, event.participant_id))

        kit.hook(trigger, execution=HookExecution.ASYNC)(record)
    over: list[tuple[str, str]] = []

    @kit.on("voice_session_ended")
    async def record_end(event: Any) -> None:
        over.append((event.room_id, event.data["participant_id"]))

    try:
        for room_id in ("room", "next"):
            await kit.create_room(room_id=room_id)
            await kit.attach_channel(room_id, "av")
        alice = await kit.join("room", "av", participant_id="alice")
        carol = await kit.join("room", "av", participant_id="carol")
        await settled(channel)
        started.clear()
        await backend.disconnect(alice)
        bob = await backend.connect("next", "bob", "av")
        assert bob.id == alice.id
        if by_kit:
            await kit.join("next", "av", session=bob)
        else:
            channel.bind_session(
                bob,
                "next",
                ChannelBinding(
                    room_id="next", channel_id="av", channel_type=ChannelType.AUDIO_VIDEO
                ),
            )
        for call in (bob, carol):
            backend.video._deliver(call.id, VideoFrame(data=b"I", keyframe=True))
        await settled(channel)
        assert over == [("room", "alice")]
        if transport is not _Silent:
            assert ended == [("room", "alice")]
            assert started == [("next", "bob")]
        assert backend.video.sent == []
        recordings = recorder.recordings.values()
        assert [r.handle.state for r in recordings] == ["stopped", "recording", "recording"]
        assert [len(r.frames) for r in recordings] == [0, 1, 1]
    finally:
        await kit.close()


@pytest.mark.parametrize("keeps_calls", [True, False])
async def test_a_live_call_gives_its_id_to_no_other(keeps_calls: bool) -> None:
    from roomkit.voice.backends.base import VoiceBackend

    class Untracked(_CallsWithVideo):
        get_session = VoiceBackend.get_session

    backend = _CallsWithVideo() if keeps_calls else Untracked()
    channel = AudioVideoChannel("av", backend=backend)
    shown: list[VideoFrame] = []
    channel.add_video_media_tap(lambda _, frame: shown.append(frame))
    async with RoomKit() as kit:
        kit.register_channel(channel)
        for room_id in ("room", "next"):
            await kit.create_room(room_id=room_id)
            await kit.attach_channel(room_id, "av")
        call = await kit.join("room", "av", participant_id="alice")
        other = VoiceSession(id=call.id, room_id="next", participant_id="bob", channel_id="av")
        await backend.simulate_session_ready(other)
        with pytest.raises(RuntimeError, match="already bound"):
            await kit.join("next", "av", session=other)
        backend.video._deliver(call.id, _make_video_frame())
        assert channel.resolve_trace_room(call.id) == "room"
        assert len(shown) == 1


class _TwoRooms:
    """A lobby and a meeting on one bridged and recorded channel: alice and
    carol in the lobby, bob in the meeting."""

    def __init__(self, *, bridge: int = 10, video_bridge: int = 10) -> None:
        from roomkit.video import MockVideoRecorder, VideoRecordingConfig
        from roomkit.video.pipeline import VideoPipelineConfig

        self.kit = RoomKit()
        self.backend = _CallsWithVideo(without_video=frozenset({"dave"}))
        self.recorder = MockVideoRecorder()
        self.rooms = {"lobby": MockMediaRecorder(), "meeting": MockMediaRecorder()}
        self.channel = AudioVideoChannel(
            "av",
            backend=self.backend,
            pipeline=AudioPipelineConfig(),
            bridge=AudioBridgeConfig(max_participants=bridge),
            video_bridge=VideoBridgeConfig(max_participants=video_bridge),
            video_pipeline=VideoPipelineConfig(
                recorder=self.recorder, recording_config=VideoRecordingConfig()
            ),
        )
        self.hooks: list[tuple[str, str, str]] = []

    async def open(self) -> None:
        kit = self.kit
        kit.register_channel(self.channel)
        for trigger in (
            HookTrigger.ON_SESSION_STARTED,
            HookTrigger.ON_VIDEO_SESSION_STARTED,
            HookTrigger.ON_VIDEO_SESSION_ENDED,
        ):

            async def record(event: Any, ctx: Any, name: str = trigger.name) -> None:
                self.hooks.append((name, ctx.room.id, event.participant_id))

            kit.hook(trigger, execution=HookExecution.ASYNC)(record)
        for room_id, recorder in self.rooms.items():
            binding = RoomRecorderBinding(recorder=recorder, config=MediaRecordingConfig())
            await kit.create_room(room_id=room_id, recorders=[binding])
            await kit.attach_channel(room_id, "av")
        self.alice = await kit.join("lobby", "av", participant_id="alice")
        self.carol = await kit.join("lobby", "av", participant_id="carol")
        self.bob = await kit.join("meeting", "av", participant_id="bob")
        await settled(self.channel)

    async def heard_and_seen_by(self, call: VoiceSession) -> tuple[set[str], set[str]]:
        """Who gets what *call* says and shows now."""
        from roomkit.voice.audio_frame import AudioFrame

        self.backend.sent_audio.clear()
        self.backend.video.sent.clear()
        self.backend.video._deliver(call.id, VideoFrame(data=b"I", keyframe=True))
        await self.backend.simulate_audio_received(call, AudioFrame(data=b"\x01\x00" * 320))
        await settled(self.channel)
        return (
            {sid for sid, _ in self.backend.sent_audio},
            {sid for sid, _ in self.backend.video.sent},
        )

    def recorded(self) -> list[tuple[str, str, int]]:
        """Each call's own recordings, as the recorder holds them."""
        return [
            (r.handle.session_id, r.handle.state, len(r.frames))
            for r in self.recorder.recordings.values()
        ]


async def test_a_live_call_moves_to_another_room_with_its_media() -> None:
    rooms = _TwoRooms()
    await rooms.open()
    alice, bob, carol = rooms.alice, rooms.bob, rooms.carol
    try:
        assert await rooms.heard_and_seen_by(alice) == ({carol.id}, {carol.id})
        left = len(rooms.rooms["lobby"].chunks)
        rooms.hooks.clear()
        await rooms.kit.join("meeting", "av", session=alice)
        assert await rooms.heard_and_seen_by(alice) == ({bob.id}, {bob.id})
        assert await rooms.heard_and_seen_by(bob) == ({alice.id}, {alice.id})
        assert await rooms.heard_and_seen_by(carol) == (set(), set())
        # The room's own recording follows, and the call's starts anew.
        assert {chunk.track_id for chunk in rooms.rooms["lobby"].chunks[left:]} == {
            f"audio:{carol.id}",
            f"video:{carol.id}",
        }
        assert f"video:{alice.id}" in {c.track_id for c in rooms.rooms["meeting"].chunks}
        assert rooms.recorded() == [
            (alice.id, "stopped", 1),
            (carol.id, "recording", 1),
            (bob.id, "recording", 1),
            (alice.id, "recording", 1),
        ]
        assert rooms.hooks == []
        await rooms.kit.leave(alice)
        await settled(rooms.channel)
        assert rooms.hooks == [("ON_VIDEO_SESSION_ENDED", "meeting", "alice")]
        assert await rooms.heard_and_seen_by(bob) == (set(), set())
    finally:
        await rooms.kit.close()


@pytest.mark.parametrize(
    "trigger", [HookTrigger.BEFORE_BRIDGE_AUDIO, HookTrigger.BEFORE_BRIDGE_VIDEO]
)
async def test_what_a_room_s_hooks_let_through_reaches_no_other_room(trigger: HookTrigger) -> None:
    rooms = _TwoRooms()
    asked, answer = asyncio.Event(), asyncio.Event()

    @rooms.kit.hook(trigger)
    async def allow(event: Any, ctx: Any) -> HookResult:
        if ctx.room.id == "lobby":
            asked.set()
            await answer.wait()
        return HookResult.allow()

    await rooms.open()
    alice, bob = rooms.alice, rooms.bob
    try:
        under_way = asyncio.create_task(rooms.heard_and_seen_by(alice))
        await asyncio.wait_for(asked.wait(), 1)
        await rooms.kit.join("meeting", "av", session=alice)
        answer.set()
        heard, seen = await under_way
        held = heard if trigger is HookTrigger.BEFORE_BRIDGE_AUDIO else seen
        assert held == set()
        assert await rooms.heard_and_seen_by(alice) == ({bob.id}, {bob.id})
    finally:
        await rooms.kit.close()


@pytest.mark.parametrize("full", ["bridge", "video_bridge"])
async def test_a_call_a_full_room_refuses_stays_where_it_was(full: str) -> None:
    rooms = _TwoRooms(**{full: 2})
    await rooms.open()
    alice, carol = rooms.alice, rooms.carol
    try:
        await rooms.kit.join(
            "meeting", "av", participant_id="dave" if full == "bridge" else "erin"
        )
        before = rooms.recorded()
        with pytest.raises(RuntimeError, match="max bridge participants"):
            await rooms.kit.join("meeting", "av", session=alice)
        assert rooms.channel.resolve_trace_room(alice.id) == "lobby"
        assert await rooms.heard_and_seen_by(alice) == ({carol.id}, {carol.id})
        assert await rooms.heard_and_seen_by(carol) == ({alice.id}, {alice.id})
        assert rooms.recorded()[:2] == [
            (alice.id, "recording", 1),
            (carol.id, "recording", 1),
        ]
        added = rooms.recorded()[len(before) :]
        assert [state for _, state, _ in added] == ["stopped"] * (full == "bridge")
        assert f"video:{alice.id}" in {c.track_id for c in rooms.rooms["lobby"].chunks}
    finally:
        await rooms.kit.close()


@pytest.mark.parametrize("lose_track", [False, True])
async def test_refused_call_cannot_receive_a_keyframe_or_leave_a_recording(
    lose_track: bool,
) -> None:
    from roomkit.video import MockVideoRecorder, VideoRecordingConfig, VideoRecordingHandle
    from roomkit.video.pipeline import VideoPipelineConfig

    requests: list[str] = []

    class Immediate(_CallVideo):
        def request_keyframe(self, session: VideoSession) -> None:
            requests.append(session.id)
            self._deliver(session.id, VideoFrame(data=b"private", keyframe=True))

    backend = _CallsWithVideo(Immediate)

    class Recorder(MockVideoRecorder):
        def start(
            self, session: VideoSession, config: VideoRecordingConfig
        ) -> VideoRecordingHandle:
            if session.participant_id == "bob":
                if not lose_track:
                    raise RuntimeError("recording refused")
                backend.video._ended(session.id)
            return super().start(session, config)

    recorder = Recorder()
    channel = AudioVideoChannel(
        "av",
        backend=backend,
        video_bridge=True,
        video_pipeline=VideoPipelineConfig(
            recorder=recorder, recording_config=VideoRecordingConfig()
        ),
    )
    kit = RoomKit()
    kit.register_channel(channel)
    try:
        room = await kit.create_room()
        await kit.attach_channel(room.id, "av")
        alice = await kit.join(room.id, "av", participant_id="alice")
        with pytest.raises(RuntimeError, match="refused|ended during admission"):
            await kit.join(room.id, "av", participant_id="bob")
        assert not requests
        assert not backend.video.sent
        others = [
            r.handle for r in recorder.recordings.values() if r.handle.session_id != alice.id
        ]
        assert [h.state for h in others] == (["stopped"] if lose_track else [])
    finally:
        await kit.close()


async def test_recording_is_finalized_even_when_avatar_close_fails() -> None:
    from roomkit.video import MockVideoRecorder, VideoRecordingConfig
    from roomkit.video.pipeline import VideoPipelineConfig

    class Avatar(MockAvatarProvider):
        async def close(self) -> None:
            raise RuntimeError("avatar failed")

    recorder = MockVideoRecorder()
    channel = AudioVideoChannel(
        "av",
        backend=_CallsWithVideo(),
        avatar=Avatar(),
        avatar_encoder=_NalEncoder([b"A"]),
        video_pipeline=VideoPipelineConfig(
            recorder=recorder, recording_config=VideoRecordingConfig()
        ),
    )
    kit = RoomKit()
    kit.register_channel(channel)
    room = await kit.create_room()
    await kit.attach_channel(room.id, "av")
    await kit.join(room.id, "av", participant_id="alice")
    with pytest.raises(ExceptionGroup, match="failed to close") as failure:
        await kit.close()
    [error] = failure.value.exceptions
    assert str(error) == "avatar failed"
    [entry] = recorder.recordings.values()
    assert entry.handle.state == "stopped"


async def test_video_recording_without_a_voice_session_registry() -> None:
    from roomkit.video import MockVideoRecorder, VideoRecordingConfig
    from roomkit.video.pipeline import VideoPipelineConfig
    from roomkit.voice.backends.base import VoiceBackend

    class Untracked(_CallsWithVideo):
        get_session = VoiceBackend.get_session

    backend = Untracked()
    recorder = MockVideoRecorder()
    channel = AudioVideoChannel(
        "av",
        backend=backend,
        video_pipeline=VideoPipelineConfig(
            recorder=recorder, recording_config=VideoRecordingConfig()
        ),
    )
    kit = RoomKit()
    kit.register_channel(channel)
    try:
        room = await kit.create_room()
        await kit.attach_channel(room.id, "av")
        call = await kit.join(room.id, "av", participant_id="alice")
        backend.video._deliver(call.id, _make_video_frame())
        await kit.leave(call)
        [entry] = recorder.recordings.values()
        assert len(entry.frames) == 1
        assert entry.handle.state == "stopped"
    finally:
        await kit.close()


@pytest.mark.parametrize("keeps_calls", [True, False])
async def test_the_next_caller_of_an_id_is_never_shown_as_the_one_still_bound(
    monkeypatch: pytest.MonkeyPatch, keeps_calls: bool
) -> None:
    from roomkit.voice.backends.base import VoiceBackend

    class Untracked(_CallsWithVideo):
        get_session = VoiceBackend.get_session

    monkeypatch.setattr("roomkit.voice.backends.mock.uuid4", lambda: MagicMock(hex="reused"))
    backend = _CallsWithVideo() if keeps_calls else Untracked()
    channel = AudioVideoChannel("av", backend=backend)
    shown: list[str] = []
    channel.add_video_media_tap(lambda video, _: shown.append(video.participant_id))
    kit = RoomKit()
    kit.register_channel(channel)
    try:
        room = await kit.create_room()
        await kit.attach_channel(room.id, "av")
        call = await kit.join(room.id, "av", participant_id="alice")
        backend.video._deliver(call.id, _make_video_frame())
        await backend.connect(room.id, "bob", "av")
        backend.video._deliver(call.id, _make_video_frame())
        assert shown == ["alice"]
    finally:
        await kit.close()


async def test_passthrough_failure_rolls_back_the_video_admission() -> None:
    from roomkit.video import MockVideoRecorder, VideoRecordingConfig
    from roomkit.video.pipeline import VideoPipelineConfig

    class Failing(_CallVideo):
        def set_video_passthrough(self, session_id: str, enabled: bool) -> None:
            raise RuntimeError("passthrough failed")

    backend = _CallsWithVideo(Failing)
    recorder = MockVideoRecorder()
    channel = AudioVideoChannel(
        "av",
        backend=backend,
        video_bridge=True,
        video_pipeline=VideoPipelineConfig(
            recorder=recorder, recording_config=VideoRecordingConfig()
        ),
    )
    kit = RoomKit()
    kit.register_channel(channel)
    try:
        room = await kit.create_room()
        await kit.attach_channel(room.id, "av")
        with pytest.raises(RuntimeError, match="passthrough failed"):
            await kit.join(room.id, "av", participant_id="alice")
        [entry] = recorder.recordings.values()
        assert entry.handle.state == "stopped"
        assert not channel._bound_calls
    finally:
        await kit.close()


async def test_track_end_fences_frames_already_queued_by_the_transport() -> None:
    backend = _CallsWithVideo()
    channel = AudioVideoChannel("av", backend=backend)
    received: list[VideoFrame] = []
    channel.add_video_media_tap(lambda _, frame: received.append(frame))
    kit = RoomKit()
    kit.register_channel(channel)
    try:
        room = await kit.create_room()
        await kit.attach_channel(room.id, "av")
        call = await kit.join(room.id, "av", participant_id="alice")
        backend.video._deliver(call.id, _make_video_frame())
        deliver = backend.video._received_callback
        track = backend.video._ended(call.id)
        assert deliver and track
        deliver(track, _make_video_frame())
        assert len(received) == 1
    finally:
        await kit.close()
