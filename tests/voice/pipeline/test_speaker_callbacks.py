"""A standalone session's diarization observers follow its capture lifetime."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor

import pytest

from roomkit.voice import AudioFrame, VoiceSession
from roomkit.voice.pipeline import AudioPipeline, AudioPipelineConfig
from roomkit.voice.pipeline.diarization import DiarizationResult, MockDiarizationProvider


def _pipeline() -> AudioPipeline:
    provider = MockDiarizationProvider(results=[DiarizationResult("A", 0.8, False)])
    return AudioPipeline(AudioPipelineConfig(diarization=provider))


def _caller() -> VoiceSession:
    return VoiceSession(id="s", room_id="room", participant_id="caller", channel_id="voice")


def test_reopening_in_a_speaker_listener_discards_the_old_notifications() -> None:
    pipeline, caller = _pipeline(), _caller()
    observed: list[str] = []

    def reopen_once(session: VoiceSession, _result: DiarizationResult) -> None:
        if not observed:
            observed.append("reopened")
            pipeline.on_session_ended(session)
            pipeline.on_session_active(session)

    pipeline.on_speaker_change(reopen_once)
    pipeline.on_speaker_change(lambda _s, _r: observed.append("speaker"))
    pipeline.on_processed_frame(lambda _s, _f: observed.append("processed"))
    try:
        for _ in range(2):
            pipeline.process_inbound(caller, AudioFrame(data=b"\x01\x00"))
        assert observed == ["reopened", "speaker", "processed"]
    finally:
        pipeline.close()


async def test_a_worker_delivers_a_lone_speaker_listener_on_the_home_loop() -> None:
    home = asyncio.get_running_loop()
    pipeline, caller = _pipeline(), _caller()
    received = home.create_future()

    def speaker(session: VoiceSession, result: DiarizationResult) -> None:
        received.set_result(
            (session is caller, result.speaker_id, asyncio.get_running_loop() is home)
        )

    try:
        # Keep the loop paused until the first listener has been registered.
        with ThreadPoolExecutor(max_workers=1) as worker:
            worker.submit(pipeline.process_inbound, caller, AudioFrame(data=b"\x01\x00")).result(2)
        pipeline.on_speaker_change(speaker)
        assert await asyncio.wait_for(received, 2) == (True, "A", True)
    finally:
        pipeline.close()


def test_reopening_before_diarization_preserves_the_new_sessions_first_speaker() -> None:
    from roomkit.voice.pipeline.vad import MockVADProvider, VADEvent, VADEventType

    provider = MockDiarizationProvider(results=[DiarizationResult("A", 0.8, False)])
    vad = MockVADProvider(events=[VADEvent(type=VADEventType.SPEECH_START)])
    pipeline = AudioPipeline(AudioPipelineConfig(vad=vad, diarization=provider))
    caller = _caller()
    observed: list[str | None] = []
    reopened = False

    def reopen_once(session: VoiceSession, _frame: AudioFrame) -> None:
        nonlocal reopened
        if not reopened:
            reopened = True
            pipeline.on_session_ended(session)
            pipeline.on_session_active(session)

    pipeline.on_speech_frame(reopen_once)
    pipeline.on_speaker_change(lambda _s, result: observed.append(result.speaker_id))
    try:
        for _ in range(2):
            pipeline.process_inbound(caller, AudioFrame(data=b"\x01\x00"))
        assert len(provider.frames) == 1
        assert observed == ["A"]
    finally:
        pipeline.close()


@pytest.mark.parametrize("lane", [False, True], ids=["session", "lane"])
@pytest.mark.parametrize("read_first", [False, True], ids=["late-read", "late-return"])
def test_a_late_diarization_result_leaves_the_reopened_session_untouched(
    lane: bool, read_first: bool
) -> None:
    from threading import Event

    entered, resume = Event(), Event()

    class Diarizer(MockDiarizationProvider):
        def process(self, frame: AudioFrame, stream: str) -> DiarizationResult | None:
            result = super().process(frame, stream) if read_first else None
            if not entered.is_set():
                entered.set()
                assert resume.wait(3)
            return result if read_first else super().process(frame, stream)

    diarizer = Diarizer(results=[DiarizationResult("A", 0.8, False)])
    pipeline = AudioPipeline(AudioPipelineConfig(diarization=diarizer))
    caller, frame = _caller(), AudioFrame(data=b"\x01\x00")
    observed: list[str | None] = []
    pipeline.on_speaker_change(lambda _s, result: observed.append(result.speaker_id))
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            if lane:
                pending = pool.submit(pipeline.process_inbound_stream, caller.id, frame)
            else:
                pending = pool.submit(pipeline.process_inbound, caller, frame)
            try:
                assert entered.wait(2)
                if lane:
                    pipeline.release_stream(caller.id)
                else:
                    pipeline.on_session_ended(caller)
                pipeline.on_session_active(caller)
            finally:
                resume.set()
            pending.result(2)
        pipeline.process_inbound(caller, frame)
        assert observed == ["A"]
    finally:
        pipeline.close()
