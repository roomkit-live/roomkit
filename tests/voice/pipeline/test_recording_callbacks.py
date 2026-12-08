"""The standalone pipeline reports the session and the provider's recording artifacts."""

import asyncio

import pytest

from roomkit.voice import VoiceSession
from roomkit.voice.pipeline import (
    AudioPipeline,
    AudioPipelineConfig,
    MockAudioRecorder,
    RecordingConfig,
)
from roomkit.voice.pipeline.recorder import RecordingHandle, RecordingResult


def test_close_reports_the_live_session_and_the_final_recording() -> None:
    recorder = MockAudioRecorder()
    pipeline = AudioPipeline(
        AudioPipelineConfig(recorder=recorder, recording_config=RecordingConfig())
    )
    session = VoiceSession(id="caller", room_id="room", participant_id="alice", channel_id="voice")
    events = []
    pipeline.on_recording_started(lambda s, h: events.append((s, h)))
    pipeline.on_recording_stopped(lambda s, r: events.append((s, r)))

    pipeline.on_session_active(session)
    session.metadata["last"] = "changed after activation"
    pipeline.close()
    pipeline.on_session_ended(session)

    (at_start, handle), (at_stop, result) = events
    assert at_start is at_stop is session
    assert at_stop.metadata["last"] == "changed after activation"
    assert isinstance(handle, RecordingHandle)
    assert isinstance(result, RecordingResult)
    assert result.id == handle.id
    assert result.urls == [handle.path]
    assert recorder.stopped == [handle]


@pytest.mark.parametrize("finish", ["end", "close"])
async def test_an_empty_recording_reports_start_before_stop(finish: str) -> None:
    recorder = MockAudioRecorder()
    pipeline = AudioPipeline(
        AudioPipelineConfig(recorder=recorder, recording_config=RecordingConfig())
    )
    session = VoiceSession(id="caller", room_id="room", participant_id="alice", channel_id="voice")
    started, release, stopped = asyncio.Event(), asyncio.Event(), asyncio.Event()
    order = []

    async def announce(_session: VoiceSession, _handle: RecordingHandle) -> None:
        started.set()
        await release.wait()
        order.append("started")

    def finalized(_session: VoiceSession, _result: RecordingResult) -> None:
        order.append("stopped")
        stopped.set()

    pipeline.on_recording_started(announce)
    pipeline.on_recording_stopped(finalized)
    pipeline.on_session_active(session)
    await asyncio.wait_for(started.wait(), timeout=2)
    if finish == "end":
        pipeline.on_session_ended(session)
    else:
        pipeline.close()
    assert len(recorder.stopped) == 1
    release.set()
    await asyncio.wait_for(stopped.wait(), timeout=2)
    await asyncio.sleep(0)
    assert order == ["started", "stopped"]
    assert not recorder.inbound_frames and not recorder.outbound_frames


async def test_a_late_recorder_start_cannot_replace_a_reopened_recording() -> None:
    import threading

    entered, release = threading.Event(), threading.Event()
    old = VoiceSession(id="caller", room_id="room", participant_id="old", channel_id="voice")
    new = VoiceSession(id="caller", room_id="room", participant_id="new", channel_id="voice")

    class SlowRecorder(MockAudioRecorder):
        def start(self, session: VoiceSession, config: RecordingConfig) -> RecordingHandle:
            handle = super().start(session, config)
            if session is old:
                entered.set()
                assert release.wait(2)
            return handle

    recorder = SlowRecorder()
    pipeline = AudioPipeline(
        AudioPipelineConfig(recorder=recorder, recording_config=RecordingConfig())
    )
    notices = []
    pipeline.on_recording_started(lambda s, h: notices.append((s.participant_id, h.id)))
    job = asyncio.create_task(asyncio.to_thread(pipeline.on_session_active, old))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        pipeline.on_session_ended(old)
        pipeline.on_session_active(new)
    finally:
        release.set()
        await job
    pipeline.close()
    assert notices == [("new", "rec_2")]
    assert sorted(h.id for h in recorder.stopped) == ["rec_1", "rec_2"]
