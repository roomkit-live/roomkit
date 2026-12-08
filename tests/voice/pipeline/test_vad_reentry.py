"""A synchronous VAD observer may supply the next frame of the same session."""

from __future__ import annotations

import pytest

from roomkit.voice import AudioFrame, VoiceSession
from roomkit.voice.pipeline import AudioPipeline, AudioPipelineConfig
from roomkit.voice.pipeline.vad import MockVADProvider, VADEvent, VADEventType


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (VADEventType.SPEECH_START, VADEventType.SPEECH_END, []),
        (VADEventType.SPEECH_END, VADEventType.SPEECH_START, [b"\x02\x00", b"\x01\x00"]),
    ],
)
def test_inline_speech_frames_follow_the_latest_boundary(
    first: VADEventType, second: VADEventType, expected: list[bytes]
) -> None:
    vad = MockVADProvider(events=[VADEvent(type=first), VADEvent(type=second)])
    pipeline = AudioPipeline(AudioPipelineConfig(vad=vad))
    session = VoiceSession(id="s", room_id="room", participant_id="caller", channel_id="voice")
    frames: list[bytes] = []

    def submit_next(caller: VoiceSession, event: VADEvent) -> None:
        if event.type == first:
            pipeline.process_inbound(caller, AudioFrame(data=b"\x02\x00"))

    pipeline.on_vad_event(submit_next)
    pipeline.on_speech_frame(lambda _s, frame: frames.append(frame.data))
    try:
        pipeline.process_inbound(session, AudioFrame(data=b"\x01\x00"))
        assert frames == expected
    finally:
        pipeline.close()
