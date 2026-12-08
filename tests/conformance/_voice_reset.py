"""Drive a reusable standalone pipeline with one resampler for both directions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from roomkit.voice import AudioFrame, VoiceSession
from roomkit.voice.pipeline import (
    AudioPipeline,
    AudioPipelineConfig,
    AudioPipelineContract,
    MockResamplerProvider,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from roomkit import RoomKit
    from tests.conformance._harness import Harness


async def reset_pipeline(
    _kit: RoomKit, _harness: Harness, spec: Mapping[str, Any]
) -> dict[str, Any]:
    converter = MockResamplerProvider()
    pipeline = AudioPipeline(
        AudioPipelineConfig(contract=AudioPipelineContract(), resampler=converter)
    )
    sessions = [
        VoiceSession(id=key, room_id="room", participant_id=key, channel_id="voice")
        for key in spec["streams"]
    ]
    frame = AudioFrame(data=bytes(2), sample_rate=16000)
    notified: list[str] = []
    pipeline.on_processed_frame(lambda s, _frame: notified.append(s.id))

    def trace_reset() -> tuple[int, list[str]]:
        converter.reset_streams.clear()
        pipeline.reset()
        keys = converter.reset_streams
        return keys.count(None), sorted(key for key in keys if key is not None)

    try:
        for session in sessions:
            pipeline.process_inbound(session, frame)
        whole, released = trace_reset()
        idle_whole, idle_released = trace_reset()
        converter.reset_streams.clear()
        for session in sessions:
            pipeline.process_inbound(session, frame)
        return {
            "whole_resets": whole,
            "released": released,
            "closed_by_reset": converter.closed,
            "idle_whole_resets": idle_whole,
            "idle_released": idle_released,
            "readmitted": list(converter.reset_streams),
            "notified": notified,
        }
    finally:
        pipeline.close()
