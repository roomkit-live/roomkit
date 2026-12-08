"""Submit session and lane frames to one standalone capture pipeline."""

from __future__ import annotations

import asyncio
import base64
import threading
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

    home = asyncio.get_running_loop()
    capture_thread: int | None = None
    finished = threading.Event()
    delivered = asyncio.Event()
    expected = sum("session" in item for item in spec["inputs"])

    def observe(session: VoiceSession, frame: AudioFrame) -> None:
        observed = {"session": session.id, "frame": frame_record(frame)}
        if spec.get("worker"):
            if not callbacks:
                observed["worker_finished_while_callback_waited"] = finished.wait(timeout=3)
            try:
                observed["on_session_runtime"] = asyncio.get_running_loop() is home
            except RuntimeError:
                observed["on_session_runtime"] = False
            observed["on_capture_thread"] = threading.get_ident() == capture_thread
        callbacks.append(observed)
        if len(callbacks) == expected:
            home.call_soon_threadsafe(delivered.set)

    pipeline.on_processed_frame(observe)

    def capture() -> None:
        nonlocal capture_thread
        capture_thread = threading.get_ident()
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

        finished.set()

    try:
        if spec.get("worker"):
            await asyncio.to_thread(capture)
            if expected:
                await asyncio.wait_for(delivered.wait(), timeout=4)
        else:
            capture()
        return {"callbacks": callbacks, "returned": returned}
    finally:
        pipeline.close()
