"""Submit session and lane frames to one standalone capture pipeline."""

from __future__ import annotations

import base64
from typing import TYPE_CHECKING, Any

from roomkit.voice import AudioFrame, VoiceSession
from roomkit.voice.pipeline import AudioPipeline, AudioPipelineConfig
from tests.conformance._voice_pipeline import add_pipeline_stages, frame_record

if TYPE_CHECKING:
    from collections.abc import Mapping

    from roomkit import RoomKit
    from tests.conformance._harness import Harness


async def process_inbound(
    _kit: RoomKit, _harness: Harness, spec: Mapping[str, Any]
) -> dict[str, Any]:
    config = AudioPipelineConfig()
    add_pipeline_stages(config, spec, [])
    pipeline = AudioPipeline(config)
    callbacks: list[dict[str, Any]] = []
    returned: list[dict[str, Any]] = []

    def observe(session: VoiceSession, frame: AudioFrame) -> None:
        callbacks.append({"session": session.id, "frame": frame_record(frame)})

    pipeline.on_processed_frame(observe)
    try:
        for item in spec["inputs"]:
            frame = AudioFrame(
                data=base64.b64decode(item["data"], validate=True),
                sample_rate=16000,
                timestamp_ms=item.get("timestamp_ms"),
            )
            if "session" in item:
                session = VoiceSession(
                    id=item["session"],
                    room_id="room",
                    participant_id=item["session"],
                    channel_id="voice",
                )
                pipeline.process_inbound(session, frame)
            else:
                result = pipeline.process_inbound_stream(item["stream"], frame)
                returned.append({"stream": item["stream"], "frame": frame_record(result.frame)})
        return {"callbacks": callbacks, "returned": returned}
    finally:
        pipeline.close()
