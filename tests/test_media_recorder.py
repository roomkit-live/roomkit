"""Tests for room-level media recording (recorder package)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

import pytest

from roomkit import (
    RoomKit,
    VideoChannel,
    VoiceChannel,
)
from roomkit.models.enums import RoomStatus
from roomkit.models.room import Room
from roomkit.recorder._room_recorder_manager import RoomRecorderManager
from roomkit.recorder.base import (
    ChannelRecordingConfig,
    MediaRecordingConfig,
    MediaRecordingHandle,
    MediaRecordingResult,
    RecordingTrack,
    RoomRecorderBinding,
)
from roomkit.recorder.mock import MockMediaRecorder
from roomkit.store.memory import InMemoryStore
from roomkit.video.backends.mock import MockVideoBackend
from roomkit.video.base import VideoSession
from roomkit.video.video_frame import VideoFrame
from roomkit.voice.backends.mock import MockVoiceBackend
from roomkit.voice.pipeline.config import AudioPipelineConfig


async def _until(ready: Callable[[], object]) -> None:
    async with asyncio.timeout(5):
        while not ready():
            await asyncio.sleep(0.005)


class _RefusingRecorder(MockMediaRecorder):
    """A recorder whose configuration is refused, as an unencrypted PyAV one is."""

    def on_recording_start(self, config: MediaRecordingConfig) -> MediaRecordingHandle:
        raise ValueError("requires encryption or storage_encrypted_at_rest=True")


class _AudioOnlyRecorder(MockMediaRecorder):
    """A recorder that refuses the tracks it cannot write, as a PyAV one does."""

    def on_track_added(self, handle: MediaRecordingHandle, track: RecordingTrack) -> None:
        if track.kind != "audio":
            raise ValueError("Unsupported recording track")
        super().on_track_added(handle, track)


class _StopFailingRecorder(MockMediaRecorder):
    """A recorder that raises when asked to stop or close."""

    def on_recording_stop(self, handle: MediaRecordingHandle) -> MediaRecordingResult:
        raise OSError("disk gone")

    def close(self) -> None:
        raise OSError("disk gone")


class _FailingStore(InMemoryStore):
    """A store whose room writes fail once ``failing`` is set."""

    failing = False

    async def create_room(self, room: Room) -> Room:
        if self.failing:
            raise RuntimeError("room write failed")
        return await super().create_room(room)


def _binding(recorder: MockMediaRecorder) -> RoomRecorderBinding:
    return RoomRecorderBinding(recorder=recorder, config=MediaRecordingConfig())


# ---------------------------------------------------------------------------
# Unit tests for MockMediaRecorder
# ---------------------------------------------------------------------------


class TestMockMediaRecorder:
    def test_recording_lifecycle(self) -> None:
        recorder = MockMediaRecorder()
        config = MediaRecordingConfig(storage="/tmp/test")
        handle = recorder.on_recording_start(config)

        assert handle.state == "recording"
        assert len(recorder.handles) == 1

        track = RecordingTrack(id="audio:s1", kind="audio", channel_id="voice-1")
        recorder.on_track_added(handle, track)
        assert len(recorder.tracks) == 1

        recorder.on_data(handle, track, b"\x00" * 320, 0.0)
        recorder.on_data(handle, track, b"\x00" * 320, 20.0)
        assert len(recorder.chunks) == 2

        recorder.on_track_removed(handle, track)
        assert len(recorder.tracks) == 0

        result = recorder.on_recording_stop(handle)
        assert handle.state == "stopped"
        assert result.size_bytes == 640
        assert len(result.tracks) == 0  # track was removed before stop

    def test_close(self) -> None:
        recorder = MockMediaRecorder()
        assert not recorder.closed
        recorder.close()
        assert recorder.closed


# ---------------------------------------------------------------------------
# Unit tests for RoomRecorderManager
# ---------------------------------------------------------------------------


class TestRoomRecorderManager:
    def test_register_and_stop(self) -> None:
        mgr = RoomRecorderManager()
        recorder = MockMediaRecorder()
        binding = RoomRecorderBinding(
            recorder=recorder, config=MediaRecordingConfig(), name="test"
        )
        mgr.register("room-1", [binding])
        assert mgr.has_recorders("room-1")

        track = RecordingTrack(id="a:1", kind="audio", channel_id="v1")
        mgr.on_track_added("room-1", track)
        mgr.on_data("room-1", track, b"\x00" * 100, 0.0)

        results = mgr.stop_room("room-1")
        assert len(results) == 1
        assert results[0].size_bytes == 100
        assert not mgr.has_recorders("room-1")

    def test_disabled_binding_skipped(self) -> None:
        mgr = RoomRecorderManager()
        recorder = MockMediaRecorder()
        binding = RoomRecorderBinding(
            recorder=recorder, config=MediaRecordingConfig(), enabled=False
        )
        mgr.register("room-1", [binding])
        assert not mgr.has_recorders("room-1")

    def test_close_stops_all(self) -> None:
        mgr = RoomRecorderManager()
        recorder = MockMediaRecorder()
        binding = RoomRecorderBinding(recorder=recorder, config=MediaRecordingConfig())
        mgr.register("room-1", [binding])
        mgr.register("room-2", [binding])
        mgr.close()
        assert not mgr.has_recorders("room-1")
        assert not mgr.has_recorders("room-2")
        assert recorder.closed

    def test_fan_out_to_multiple_recorders(self) -> None:
        mgr = RoomRecorderManager()
        r1 = MockMediaRecorder()
        r2 = MockMediaRecorder()
        mgr.register(
            "room-1",
            [
                RoomRecorderBinding(recorder=r1, config=MediaRecordingConfig()),
                RoomRecorderBinding(recorder=r2, config=MediaRecordingConfig()),
            ],
        )
        track = RecordingTrack(id="a:1", kind="audio", channel_id="v1")
        mgr.on_track_added("room-1", track)
        mgr.on_data("room-1", track, b"\x00" * 50, 0.0)

        assert len(r1.chunks) == 1
        assert len(r2.chunks) == 1

    def test_register_is_all_or_nothing(self) -> None:
        mgr = RoomRecorderManager()
        started = MockMediaRecorder()

        with pytest.raises(ValueError, match="requires encryption"):
            mgr.register("room-1", [_binding(started), _binding(_RefusingRecorder())])

        assert started.handles[0].state == "stopped"
        assert not mgr.has_recorders("room-1")

    def test_a_refused_track_is_declared_to_no_recording(self) -> None:
        """RFC §12.11: a recorder may refuse a declaration. The room then does
        not carry that track: the recordings already told of it end it, and
        one that starts later is not refused for it."""
        manager, first = RoomRecorderManager(), MockMediaRecorder()
        manager.register("room-1", [_binding(first), _binding(_AudioOnlyRecorder())])
        voice = RecordingTrack(id="voice", kind="audio", channel_id="c")
        manager.on_track_added("room-1", voice)

        with pytest.raises(ValueError, match="Unsupported recording track"):
            manager.on_track_added(
                "room-1", RecordingTrack(id="slides", kind="slides", channel_id="c")
            )

        assert first.tracks == [voice]
        later = _AudioOnlyRecorder()
        assert manager.register("room-1", [_binding(later)])
        assert later.tracks == [voice]

    def test_start_files_nothing_until_adopted(self) -> None:
        mgr = RoomRecorderManager()
        active = mgr.start("room-1", [_binding(MockMediaRecorder())])
        assert not mgr.has_recorders("room-1")

        handles = mgr.adopt("room-1", active, organization_id=None)

        assert mgr.has_recorders("room-1")
        assert handles[0].room_id == "room-1"

    def test_a_recorder_that_fails_to_stop_does_not_hold_the_others(self) -> None:
        mgr = RoomRecorderManager()
        healthy = MockMediaRecorder()
        mgr.register("room-1", [_binding(_StopFailingRecorder()), _binding(healthy)])

        results = mgr.stop_room("room-1")

        assert [r.id for r in results] == [healthy.handles[0].id]
        assert healthy.handles[0].state == "stopped"
        assert not mgr.has_recorders("room-1")

    def test_close_reaches_every_recorder_past_a_failing_one(self) -> None:
        mgr = RoomRecorderManager()
        healthy = MockMediaRecorder()
        mgr.register("room-1", [_binding(_StopFailingRecorder())])
        mgr.register("room-2", [_binding(healthy)])

        mgr.close()

        assert healthy.handles[0].state == "stopped"
        assert healthy.closed


class TestRoomCreationWithRecorders:
    """A recorder that refuses fails room creation before anything is written (RFC §12.11)."""

    async def test_a_refusing_recorder_writes_no_room(self) -> None:
        kit = RoomKit()

        with pytest.raises(ValueError, match="requires encryption"):
            await kit.create_room(room_id="r1", recorders=[_binding(_RefusingRecorder())])

        assert await kit.store.get_room("r1") is None
        await kit.close()

    async def test_a_refusal_stops_the_recordings_already_started(self) -> None:
        kit = RoomKit()
        started = MockMediaRecorder()

        with pytest.raises(ValueError):
            await kit.create_room(
                room_id="r1", recorders=[_binding(started), _binding(_RefusingRecorder())]
            )

        assert started.handles[0].state == "stopped"
        assert not kit._room_recorder_mgr.has_recorders("r1")  # noqa: SLF001
        await kit.close()

    async def test_a_failed_room_write_stops_its_recordings_only(self) -> None:
        store = _FailingStore()
        kit = RoomKit(store=store)
        existing = MockMediaRecorder()
        await kit.create_room(room_id="r1", recorders=[_binding(existing)])
        store.failing = True
        newcomer = MockMediaRecorder()

        with pytest.raises(RuntimeError, match="room write failed"):
            await kit.create_room(room_id="r1", recorders=[_binding(newcomer)])

        assert newcomer.handles[0].state == "stopped"
        assert existing.handles[0].state == "recording"
        assert kit._room_recorder_mgr.has_recorders("r1")  # noqa: SLF001
        await kit.close()

    async def test_a_recorder_failing_to_stop_still_lets_the_room_close(self) -> None:
        kit = RoomKit()
        healthy = MockMediaRecorder()
        await kit.create_room(
            room_id="r1", recorders=[_binding(_StopFailingRecorder()), _binding(healthy)]
        )

        await kit.close_room("r1")

        assert healthy.handles[0].state == "stopped"
        assert (await kit.get_room("r1")).status == RoomStatus.CLOSED
        await kit.close()


# ---------------------------------------------------------------------------
# Integration tests: video channel → room recorder
# ---------------------------------------------------------------------------


class TestVideoRoomRecording:
    @pytest.mark.parametrize("remote", [False, True])
    async def test_video_recording_ends_before_id_reuse(self, remote: bool) -> None:
        recorder = MockMediaRecorder()
        backend = MockVideoBackend()
        kit = RoomKit()
        kit.register_channel(VideoChannel("camera", backend=backend))
        first = await kit.create_room(
            recorders=[RoomRecorderBinding(recorder=recorder, config=MediaRecordingConfig())]
        )
        second = await kit.create_room()
        for room in (first, second):
            await kit.attach_channel(room.id, "camera")
        try:
            old = VideoSession("same", first.id, "old", "camera")
            new = VideoSession("same", second.id, "new", "camera")
            await kit.join(first.id, "camera", session=old)
            await backend.simulate_video_received(old, VideoFrame(data=b"first"))
            if remote:
                await backend.simulate_client_disconnected(old)
            else:
                await kit.leave(old)
            await kit.join(second.id, "camera", session=new)
            await backend.simulate_video_received(new, VideoFrame(data=b"private"))
            assert [chunk.data for chunk in recorder.chunks] == [b"first"]
            assert recorder.tracks == []
        finally:
            await kit.close()

    async def test_video_frames_reach_recorder(self) -> None:
        recorder = MockMediaRecorder()
        backend = MockVideoBackend()
        ch = VideoChannel(
            "video-1",
            backend=backend,
            recording=ChannelRecordingConfig(video=True),
        )
        kit = RoomKit()
        kit.register_channel(ch)
        room = await kit.create_room(
            recorders=[RoomRecorderBinding(recorder=recorder, config=MediaRecordingConfig())]
        )
        await kit.attach_channel(room.id, "video-1")

        session = await kit.join(room.id, "video-1", participant_id="user-1")

        # Simulate video frames
        frame = VideoFrame(data=b"\xff" * 100, codec="h264", timestamp_ms=0.0)
        await backend.simulate_video_received(session, frame)
        frame2 = VideoFrame(data=b"\xfe" * 100, codec="h264", timestamp_ms=33.3)
        await backend.simulate_video_received(session, frame2)

        assert len(recorder.tracks) == 1
        assert recorder.tracks[0].kind == "video"
        assert len(recorder.chunks) == 2

        await kit.leave(session)
        await kit.close()

    async def test_records_by_default_without_channel_config(self) -> None:
        """VideoChannel without recording config records by default (opt-out)."""
        recorder = MockMediaRecorder()
        backend = MockVideoBackend()
        ch = VideoChannel("video-1", backend=backend)  # no recording=...
        kit = RoomKit()
        kit.register_channel(ch)
        room = await kit.create_room(
            recorders=[RoomRecorderBinding(recorder=recorder, config=MediaRecordingConfig())]
        )
        await kit.attach_channel(room.id, "video-1")
        session = await kit.join(room.id, "video-1", participant_id="user-1")

        frame = VideoFrame(data=b"\xff" * 50, codec="h264", timestamp_ms=0.0)
        await backend.simulate_video_received(session, frame)

        assert len(recorder.chunks) == 1
        await kit.leave(session)
        await kit.close()

    async def test_opt_out_video_recording(self) -> None:
        """VideoChannel with recording=ChannelRecordingConfig(video=False) opts out."""
        recorder = MockMediaRecorder()
        backend = MockVideoBackend()
        ch = VideoChannel(
            "video-1",
            backend=backend,
            recording=ChannelRecordingConfig(video=False),
        )
        kit = RoomKit()
        kit.register_channel(ch)
        room = await kit.create_room(
            recorders=[RoomRecorderBinding(recorder=recorder, config=MediaRecordingConfig())]
        )
        await kit.attach_channel(room.id, "video-1")
        session = await kit.join(room.id, "video-1", participant_id="user-1")

        frame = VideoFrame(data=b"\xff" * 50, codec="h264", timestamp_ms=0.0)
        await backend.simulate_video_received(session, frame)

        assert len(recorder.chunks) == 0
        await kit.leave(session)
        await kit.close()


# ---------------------------------------------------------------------------
# Integration tests: voice channel → room recorder
# ---------------------------------------------------------------------------


class TestVoiceRoomRecording:
    async def test_audio_frames_reach_recorder(self) -> None:
        recorder = MockMediaRecorder()
        backend = MockVoiceBackend()
        pipeline = AudioPipelineConfig()
        ch = VoiceChannel(
            "voice-1",
            backend=backend,
            pipeline=pipeline,
            recording=ChannelRecordingConfig(audio=True),
        )
        kit = RoomKit(voice=backend)
        kit.register_channel(ch)
        room = await kit.create_room(
            recorders=[RoomRecorderBinding(recorder=recorder, config=MediaRecordingConfig())]
        )
        await kit.attach_channel(room.id, "voice-1")

        session = await kit.connect_voice(room.id, "user-1", "voice-1")

        # Simulate audio frames — they go through the pipeline
        from roomkit.voice.audio_frame import AudioFrame

        for _i in range(5):
            await backend.simulate_audio_received(session, AudioFrame(data=b"\x00" * 320))
        await _until(lambda: recorder.chunks)

        assert len(recorder.tracks) == 1
        assert recorder.tracks[0].kind == "audio"
        assert recorder.tracks[0].codec == "pcm_s16le"
        assert len(recorder.chunks) >= 1

        await kit.disconnect_voice(session)
        await kit.close()

    async def test_outbound_tts_audio_mixed_into_recording(self) -> None:
        """TTS (outbound) audio is mixed into the inbound recording track."""
        from roomkit.channels.ai import AIChannel
        from roomkit.providers.ai.mock import MockAIProvider
        from roomkit.voice.audio_frame import AudioFrame
        from roomkit.voice.pipeline import MockVADProvider
        from roomkit.voice.pipeline.vad.base import VADEvent, VADEventType
        from roomkit.voice.stt.mock import MockSTTProvider
        from roomkit.voice.tts.mock import MockTTSProvider

        recorder = MockMediaRecorder()
        backend = MockVoiceBackend()
        stt = MockSTTProvider(transcripts=["Hello"])
        tts = MockTTSProvider()
        ai = MockAIProvider(responses=["Hi there!"])
        vad = MockVADProvider(
            events=[
                VADEvent(type=VADEventType.SPEECH_START),
                VADEvent(type=VADEventType.SPEECH_END, audio_bytes=b"\x00" * 320),
            ]
        )
        pipeline = AudioPipelineConfig(vad=vad)

        ch = VoiceChannel("voice-1", stt=stt, tts=tts, backend=backend, pipeline=pipeline)
        ai_ch = AIChannel("ai-1", provider=ai, system_prompt="Be helpful")
        kit = RoomKit(voice=backend)
        kit.register_channel(ch)
        kit.register_channel(ai_ch)

        room = await kit.create_room(
            recorders=[RoomRecorderBinding(recorder=recorder, config=MediaRecordingConfig())]
        )
        await kit.attach_channel(room.id, "voice-1")
        await kit.attach_channel(room.id, "ai-1")

        session = await kit.connect_voice(room.id, "user-1", "voice-1")

        # Simulate speech → STT → AI → TTS → outbound audio
        await backend.simulate_audio_received(session, AudioFrame(data=b"\x00" * 320))
        await backend.simulate_audio_received(session, AudioFrame(data=b"\x00" * 320))
        await _until(lambda: backend.sent_audio)

        # TTS was called and audio sent to backend
        assert len(tts.calls) >= 1, "TTS should have been called"
        assert len(backend.sent_audio) >= 1, "Backend should have received TTS audio"

        # Send more inbound frames to drain the outbound mixing buffer
        chunks_before = len(recorder.chunks)
        for _ in range(10):
            await backend.simulate_audio_received(session, AudioFrame(data=b"\x00" * 320))
        await _until(lambda: len(recorder.chunks) > chunks_before)

        # Verify inbound frames are being recorded (mixed with any pending outbound)
        assert len(recorder.chunks) > chunks_before
        # Single track for mixed audio
        assert len(recorder.tracks) == 1

        await kit.disconnect_voice(session)
        await kit.close()


# ---------------------------------------------------------------------------
# Integration test: room close stops recorders
# ---------------------------------------------------------------------------


class TestRoomCloseStopsRecording:
    async def test_close_room_stops_recorders(self) -> None:
        recorder = MockMediaRecorder()
        kit = RoomKit()
        room = await kit.create_room(
            recorders=[RoomRecorderBinding(recorder=recorder, config=MediaRecordingConfig())]
        )
        # Verify recording started
        assert len(recorder.handles) == 1
        assert recorder.handles[0].state == "recording"

        await kit.close_room(room.id)

        # Verify recording stopped
        assert len(recorder.results) == 1
        assert recorder.handles[0].state == "stopped"
        await kit.close()

    async def test_framework_close_stops_all(self) -> None:
        recorder = MockMediaRecorder()
        kit = RoomKit()
        await kit.create_room(
            room_id="r1",
            recorders=[RoomRecorderBinding(recorder=recorder, config=MediaRecordingConfig())],
        )
        await kit.close()
        assert recorder.closed
