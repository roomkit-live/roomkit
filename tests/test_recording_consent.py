"""ON_RECORDING_STARTED is a consent point on every path (RFC §17.6).

"Implementations that support audio recording MUST provide a mechanism for
recording consent management" and the hook SHOULD fire before any audio is
captured. The conference path did that; the voice pipeline announced *after*
starting the recorder, so the first frames were tapped while the announcement
was still in flight, and the room-level recorder announced nothing at all.
"""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

from roomkit import HookExecution, HookTrigger, RoomKit, VoiceChannel
from roomkit.voice.audio_frame import AudioFrame
from roomkit.voice.backends.mock import MockVoiceBackend
from roomkit.voice.base import VoiceSession
from roomkit.voice.pipeline import (
    AudioPipeline,
    AudioPipelineConfig,
    MockAudioRecorder,
    MockVADProvider,
    RecordingConfig,
)


def _session() -> VoiceSession:
    return VoiceSession(id="s1", room_id="r1", participant_id="p1", channel_id="voice-1")


def _frame() -> AudioFrame:
    return AudioFrame(data=b"\x01\x02" * 160, sample_rate=16000)


class TestVoicePipelineWaitsForItsAnnouncement:
    async def test_pipeline_built_before_async_binds_when_the_session_starts(self) -> None:
        recorder = MockAudioRecorder()
        released = asyncio.Event()

        async def slow_announcement(session: VoiceSession, handle: object) -> None:
            await released.wait()

        pipeline = await asyncio.to_thread(
            AudioPipeline,
            AudioPipelineConfig(
                vad=MockVADProvider(),
                recorder=recorder,
                recording_config=RecordingConfig(),
            ),
        )
        assert pipeline._home_loop is None
        pipeline.on_recording_started(slow_announcement)

        session = _session()
        pipeline.on_session_active(session)
        assert pipeline._home_loop is asyncio.get_running_loop()
        pipeline.process_inbound(session, _frame())
        assert recorder.inbound_frames == []

        released.set()
        await asyncio.sleep(0.01)
        pipeline.process_inbound(session, _frame())
        assert len(recorder.inbound_frames) == 1

    async def test_offloop_async_consent_fails_closed(self) -> None:
        recorder = MockAudioRecorder()

        async def announcement(session: VoiceSession, handle: object) -> None:
            raise AssertionError("no loop exists on which to hear this announcement")

        pipeline = await asyncio.to_thread(
            AudioPipeline,
            AudioPipelineConfig(
                vad=MockVADProvider(),
                recorder=recorder,
                recording_config=RecordingConfig(),
            ),
        )
        pipeline.on_recording_started(announcement)
        session = _session()

        await asyncio.to_thread(pipeline.on_session_active, session)
        await asyncio.to_thread(pipeline.process_inbound, session, _frame())

        assert recorder.inbound_frames == []
        assert len(recorder.stopped) == 1

    async def test_no_frame_is_tapped_before_the_announcement_returns(self) -> None:
        recorder = MockAudioRecorder()
        released = asyncio.Event()

        async def slow_announcement(session: VoiceSession, handle: object) -> None:
            await released.wait()

        pipeline = AudioPipeline(
            AudioPipelineConfig(
                vad=MockVADProvider(),
                recorder=recorder,
                recording_config=RecordingConfig(),
            )
        )
        pipeline.on_recording_started(slow_announcement)

        session = _session()
        pipeline.on_session_active(session)
        await asyncio.sleep(0)

        # Audio arriving while the announcement is being heard reaches no
        # recorder: pre-consent audio is not captured.
        pipeline.process_inbound(session, _frame())
        assert recorder.inbound_frames == []

        released.set()
        await asyncio.sleep(0.01)

        pipeline.process_inbound(session, _frame())
        assert len(recorder.inbound_frames) == 1

    async def test_a_late_announcement_cannot_admit_a_reopened_session(self) -> None:
        recorder = MockAudioRecorder()
        pipeline = AudioPipeline(
            AudioPipelineConfig(recorder=recorder, recording_config=RecordingConfig())
        )
        old, new = _session(), _session()
        release_old, release_new = asyncio.Event(), asyncio.Event()
        old_done, new_done = asyncio.Event(), asyncio.Event()

        async def announce(session: VoiceSession, handle: object) -> None:
            release, done = (release_old, old_done) if session is old else (release_new, new_done)
            await release.wait()
            done.set()

        pipeline.on_recording_started(announce)
        pipeline.on_session_active(old)
        pipeline.on_session_ended(old)
        pipeline.on_session_active(new)
        release_old.set()
        await asyncio.wait_for(old_done.wait(), timeout=1)
        pipeline.process_inbound(new, _frame())
        assert recorder.inbound_frames == []

        release_new.set()
        await asyncio.wait_for(new_done.wait(), timeout=1)
        pipeline.process_inbound(new, _frame())
        assert [handle for handle, _ in recorder.inbound_frames] == ["rec_2"]
        pipeline.on_session_ended(new)

    async def test_a_refusal_during_the_announcement_records_nothing(self) -> None:
        """Refusing means stopping the recording from inside the hook."""
        recorder = MockAudioRecorder()
        pipeline = AudioPipeline(
            AudioPipelineConfig(
                vad=MockVADProvider(),
                recorder=recorder,
                recording_config=RecordingConfig(),
            )
        )
        session = _session()

        async def refuse(sess: VoiceSession, handle: object) -> None:
            pipeline.on_session_ended(sess)

        pipeline.on_recording_started(refuse)
        pipeline.on_session_active(session)
        await asyncio.sleep(0.01)

        pipeline.process_inbound(session, _frame())
        assert recorder.inbound_frames == []

    def test_without_a_subscriber_recording_is_not_delayed(self) -> None:
        """Nobody is listening, so there is no announcement to wait for —
        deferring would drop the first frames of every session for nothing."""
        recorder = MockAudioRecorder()
        pipeline = AudioPipeline(
            AudioPipelineConfig(
                vad=MockVADProvider(),
                recorder=recorder,
                recording_config=RecordingConfig(),
            )
        )
        session = _session()
        pipeline.on_session_active(session)

        pipeline.process_inbound(session, _frame())
        assert len(recorder.inbound_frames) == 1


@pytest.mark.parametrize("hook_in_same_room", [False, True])
async def test_capture_admission_depends_on_the_session_rooms_hook(
    hook_in_same_room: bool,
) -> None:
    class Recorder(MockAudioRecorder):
        def stop(self, handle):  # noqa: ANN001, ANN202
            result = super().stop(handle)
            discarded.set()
            return result

    discarded = asyncio.Event()
    recorder = Recorder()
    kit = RoomKit()
    backend = MockVoiceBackend()
    channel = VoiceChannel(
        "phone",
        backend=backend,
        pipeline=AudioPipelineConfig(recorder=recorder, recording_config=RecordingConfig()),
    )
    kit.register_channel(channel)
    room = await kit.create_room(room_id="r1")
    other = await kit.create_room(room_id="other")
    binding = await kit.attach_channel(room.id, "phone")
    session = await backend.connect(room.id, "me", "phone")
    calls = []

    async def consent(event, ctx):  # noqa: ANN001, ANN202
        calls.append(event.id)

    await kit.add_room_hook(
        room.id if hook_in_same_room else other.id,
        HookTrigger.ON_RECORDING_STARTED,
        HookExecution.ASYNC,
        consent,
    )
    try:
        with patch.object(kit, "_build_context", side_effect=OSError("store unavailable")):
            channel.bind_session(session, room.id, binding)
            if hook_in_same_room:
                await asyncio.wait_for(discarded.wait(), timeout=1)
            assert channel._pipeline is not None
            channel._pipeline.process_inbound(session, _frame())
        assert len(recorder.inbound_frames) == (0 if hook_in_same_room else 1)
        assert calls == []
    finally:
        await kit.close()


class TestRoomLevelRecordingAnnounces:
    async def test_a_room_recorder_fires_the_hook(self) -> None:
        from roomkit.recorder.base import MediaRecordingConfig, RoomRecorderBinding
        from roomkit.recorder.mock import MockMediaRecorder

        kit = RoomKit()
        announced: list[object] = []

        @kit.hook(HookTrigger.ON_RECORDING_STARTED, HookExecution.ASYNC)
        async def on_started(event, ctx):  # noqa: ANN001
            announced.append(event)

        recorder = MockMediaRecorder()
        await kit.create_room(
            room_id="r1",
            recorders=[RoomRecorderBinding(recorder=recorder, config=MediaRecordingConfig())],
        )
        await asyncio.sleep(0.01)

        assert len(announced) == 1
        assert announced[0].room_id == "r1"
        # No participant session behind a room-level recording.
        assert announced[0].session is None
