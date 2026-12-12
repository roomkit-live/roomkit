"""The standalone pipeline reports the session and the provider's recording artifacts."""

import asyncio

import pytest

from roomkit.voice import VoiceSession
from roomkit.voice.audio_frame import AudioFrame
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


@pytest.mark.parametrize("finish", ["end", "reset", "close"])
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
    elif finish == "reset":
        pipeline.reset()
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


async def test_an_awaitable_start_callback_gates_both_audio_directions() -> None:
    recorder = MockAudioRecorder()
    pipeline = AudioPipeline(
        AudioPipelineConfig(recorder=recorder, recording_config=RecordingConfig())
    )
    session = VoiceSession(id="caller", room_id="room", participant_id="alice", channel_id="voice")
    frame = AudioFrame(data=bytes(320), sample_rate=16000)
    permission = asyncio.get_running_loop().create_future()
    pipeline.on_recording_started(lambda _s, _h: permission)
    pipeline.on_session_active(session)
    pipeline.process_inbound(session, frame)
    pipeline.process_outbound(session, frame)
    assert not recorder.inbound_frames and not recorder.outbound_frames
    permission.set_result(None)
    await asyncio.sleep(0)
    pipeline.process_inbound(session, frame)
    pipeline.process_outbound(session, frame)
    assert len(recorder.inbound_frames) == len(recorder.outbound_frames) == 1
    pipeline.close()


def test_close_prevents_a_stop_observer_from_reopening_the_recorder() -> None:
    recorder = MockAudioRecorder()
    pipeline = AudioPipeline(
        AudioPipelineConfig(recorder=recorder, recording_config=RecordingConfig())
    )
    session = VoiceSession(id="caller", room_id="room", participant_id="alice", channel_id="voice")
    pipeline.on_recording_stopped(lambda s, _r: pipeline.on_session_active(s))
    pipeline.on_session_active(session)
    pipeline.close()
    pipeline.process_outbound(session, AudioFrame(data=bytes(320), sample_rate=16000))
    assert len(recorder.started) == len(recorder.stopped) == 1
    assert not recorder.outbound_frames


@pytest.mark.parametrize("direction", ["inbound", "outbound"])
async def test_audio_in_flight_cannot_move_to_a_new_recording(
    direction: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from roomkit.voice.pipeline import AudioPipelineContract, MockResamplerProvider
    from roomkit.voice.pipeline.postprocessor.base import AudioPostProcessor

    entered, resume = threading.Event(), threading.Event()

    def pause(frame: AudioFrame, *_: object) -> AudioFrame:
        entered.set()
        assert resume.wait(2)
        return frame

    class Postprocessor(AudioPostProcessor):
        name = "test"
        process = staticmethod(pause)

    resampler = MockResamplerProvider()
    if direction == "inbound":
        monkeypatch.setattr(resampler, "resample", pause)
    recorder = MockAudioRecorder()
    pipeline = AudioPipeline(
        AudioPipelineConfig(
            recorder=recorder,
            recording_config=RecordingConfig(),
            resampler=resampler,
            contract=AudioPipelineContract(),
            postprocessors=[Postprocessor()] if direction == "outbound" else [],
        )
    )
    old = VoiceSession(id="caller", room_id="room", participant_id="old", channel_id="voice")
    new = VoiceSession(id="caller", room_id="room", participant_id="new", channel_id="voice")
    permission = asyncio.Event()
    pipeline.on_recording_started(lambda s, _: permission.wait() if s is old else None)
    pipeline.on_session_active(old)
    process = pipeline.process_inbound if direction == "inbound" else pipeline.process_outbound
    job = asyncio.create_task(asyncio.to_thread(process, old, AudioFrame(data=bytes(320))))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        pipeline.on_session_ended(old)
        pipeline.on_session_active(new)
    finally:
        resume.set()
        await job
        permission.set()
        pipeline.close()
    assert recorder.inbound_frames == recorder.outbound_frames == []


@pytest.mark.parametrize("blocked", ["start", "stop"])
async def test_provider_close_follows_an_in_flight_start_or_refusal(blocked: str) -> None:
    import threading

    entered, resume = threading.Event(), threading.Event()
    order = []

    class BlockingRecorder(MockAudioRecorder):
        def pause(self, operation: str) -> None:
            if operation == blocked:
                entered.set()
                assert resume.wait(2)
            order.append(operation)

        def start(self, session: VoiceSession, config: RecordingConfig) -> RecordingHandle:
            self.pause("start")
            return super().start(session, config)

        def stop(self, handle: RecordingHandle) -> RecordingResult:
            self.pause("stop")
            return super().stop(handle)

        def close(self) -> None:
            order.append("close")
            super().close()

    def refuse(_session: VoiceSession, _handle: RecordingHandle) -> None:
        raise ValueError("consent refused")

    recorder = BlockingRecorder()
    pipeline = AudioPipeline(
        AudioPipelineConfig(recorder=recorder, recording_config=RecordingConfig())
    )
    session = VoiceSession(id="caller", room_id="room", participant_id="alice", channel_id="voice")
    pipeline.on_recording_started(refuse)
    job = asyncio.create_task(asyncio.to_thread(pipeline.on_session_active, session))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        pipeline.close()
    finally:
        resume.set()
        await job
    assert order == ["start", "stop", "close"]


def test_each_recording_uses_the_provider_that_opened_it() -> None:
    unused, first, second = MockAudioRecorder(), MockAudioRecorder(), MockAudioRecorder()
    config = AudioPipelineConfig(recorder=unused, recording_config=RecordingConfig())
    pipeline = AudioPipeline(config)
    one = VoiceSession(id="one", room_id="room", participant_id="alice", channel_id="voice")
    two = VoiceSession(id="two", room_id="room", participant_id="bob", channel_id="voice")
    config.recorder = first
    pipeline.on_session_active(one)
    config.recorder = second
    pipeline.on_session_active(two)
    frame = AudioFrame(data=bytes(320))
    for session in (one, two):
        pipeline.process_inbound(session, frame)
        pipeline.process_outbound(session, frame)
    pipeline.on_session_ended(one)
    pipeline.close()
    assert not unused.closed and not unused.stopped
    for provider in (first, second):
        assert len(provider.inbound_frames) == len(provider.outbound_frames) == 1
        assert len(provider.stopped) == 1 and provider.closed


def test_reset_reports_the_final_wav_once_and_a_new_recording_survives() -> None:
    import tempfile
    import wave
    from pathlib import Path

    from roomkit.voice.pipeline.recorder.wav import WavFileRecorder

    with tempfile.TemporaryDirectory() as directory:
        config = RecordingConfig(storage=directory, storage_encrypted_at_rest=True)
        pipeline = AudioPipeline(
            AudioPipelineConfig(recorder=WavFileRecorder(), recording_config=config)
        )
        sessions = [
            VoiceSession(id=key, room_id="room", participant_id=key, channel_id="voice")
            for key in ("first", "next")
        ]
        stopped = []

        def report(session: VoiceSession, result: RecordingResult) -> None:
            stopped.append((session, result))
            if session is sessions[0]:
                pipeline.on_session_active(sessions[1])

        pipeline.on_recording_stopped(report)
        pipeline.on_session_active(sessions[0])
        for index, session in enumerate(sessions, 1):
            pipeline.process_outbound(
                session, AudioFrame(data=bytes(3200 * index), sample_rate=16000)
            )
            pipeline.reset()
        pipeline.close()
        assert [s for s, _ in stopped] == sessions
        assert len({r.id for _, r in stopped}) == 2
        for index, (_, result) in enumerate(stopped, 1):
            (url,) = result.urls
            # Resolved: macOS gives /var/folders, its link to /private/var.
            assert Path(url).parent.resolve() == Path(directory).resolve()
            with wave.open(url, "rb") as wav:
                assert wav.getnframes() == 1600 * index


def test_reset_reports_the_recording_even_when_a_resampler_fails() -> None:
    from roomkit.voice.pipeline import MockResamplerProvider

    class BrokenResampler(MockResamplerProvider):
        def reset(self, stream: str | None = None) -> None:
            if stream is None:
                raise ValueError("resampler reset failed")
            super().reset(stream)

    recorder = MockAudioRecorder()
    pipeline = AudioPipeline(
        AudioPipelineConfig(
            resampler=BrokenResampler(), recorder=recorder, recording_config=RecordingConfig()
        )
    )
    session = VoiceSession(id="caller", room_id="room", participant_id="alice", channel_id="voice")
    stopped = []
    pipeline.on_recording_stopped(lambda s, result: stopped.append((s, result.urls)))
    pipeline.on_session_active(session)
    with pytest.raises(ValueError, match="resampler reset failed"):
        pipeline.reset()
    pipeline.process_outbound(session, AudioFrame(data=bytes(320)))
    pipeline.close()
    (handle,) = recorder.stopped
    assert stopped == [(session, [handle.path])]
    assert recorder.outbound_frames == []
