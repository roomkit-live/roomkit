"""Read back real per-participant conference recordings (RFC §12.10.8)."""

from __future__ import annotations

import asyncio
import wave
from pathlib import Path

import pytest

from roomkit import (
    ConferenceRecordingConfig,
    ConferenceRecordingStopped,
    MockConferenceBackend,
    RoomKit,
)
from roomkit.channels.conference import ConferenceChannel
from roomkit.models.enums import HookExecution, HookTrigger
from roomkit.recorder.pyav import PyAVMediaRecorder
from roomkit.voice.audio_frame import AudioFrame
from tests.conference.lane_audio import drain_recordings

av = pytest.importorskip("av")
pytest.importorskip("numpy")


@pytest.mark.parametrize("container", ["wav", "mp4"])
async def test_conference_files_play_back_per_participant(tmp_path: Path, container: str) -> None:
    kit = RoomKit()
    backend = MockConferenceBackend()
    config = ConferenceRecordingConfig(storage=str(tmp_path), storage_encrypted_at_rest=True)
    if container == "mp4":
        config.format = "mp4"
    channel = ConferenceChannel(
        "conf", backend=backend, recorder=PyAVMediaRecorder(), recording=config
    )
    kit.register_channel(channel)
    stopped: list[ConferenceRecordingStopped] = []
    finished = asyncio.Event()

    @kit.hook(HookTrigger.ON_RECORDING_STOPPED, execution=HookExecution.ASYNC)
    async def on_stop(event: ConferenceRecordingStopped, ctx: object) -> None:
        stopped.append(event)
        if len(stopped) == 2:
            finished.set()

    samples = {
        "alice": (b"\x00\x10" * 20 + b"\x00\xf0" * 20) * 8,
        "bob": (b"\x00\x20" * 10 + b"\x00\xe0" * 10) * 16,
    }
    try:
        await kit.create_room("meeting")
        await kit.attach_channel("meeting", "conf")
        for participant, data in samples.items():
            await backend.simulate_participant_joined("meeting", participant)
            track = await backend.simulate_track_published("meeting", participant)
            for _ in range(25):
                await backend.simulate_audio(track, AudioFrame(data=data, sample_rate=16000))
        await drain_recordings(channel)
        await kit.detach_channel("meeting", "conf")
        await asyncio.wait_for(finished.wait(), timeout=5)
    finally:
        await kit.close()

    assert len(stopped) == 2
    assert {event.participant_id for event in stopped} == samples.keys()
    assert len({event.url for event in stopped}) == 2
    for event in stopped:
        assert event.format == container
        _check_audio(event, samples[event.participant_id] * 25)


def _check_audio(event: ConferenceRecordingStopped, expected: bytes) -> None:
    if event.format == "wav":
        with wave.open(event.url) as audio:
            assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (
                16000,
                1,
                2,
            )
            assert audio.readframes(audio.getnframes()) == expected
    else:
        with av.open(event.url) as mp4:
            assert mp4.streams.audio[0].codec_context.name == "aac"
            assert sum(frame.samples for frame in mp4.decode(audio=0)) >= len(expected) // 2
