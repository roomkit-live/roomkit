"""Exercise stream-local and global cancellers through the standalone pipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from roomkit.voice import AudioFrame, VoiceCapability
from roomkit.voice.pipeline import AudioPipeline, AudioPipelineConfig
from roomkit.voice.pipeline.aec.base import AECProvider
from roomkit.voice.pipeline.aec.mock import MockAECProvider

if TYPE_CHECKING:
    from collections.abc import Mapping

    from roomkit import RoomKit
    from tests.conformance._harness import Harness


class _Echo(MockAECProvider):
    def __init__(self) -> None:
        super().__init__()
        self.frames_seen: list[dict[str, str]] = []

    def reset(self, stream: str) -> None:
        self.frames_seen.append({"stream": stream, "call": "reset"})

    def feed_reference(self, frame: AudioFrame, stream: str) -> None:
        self.frames_seen.append({"stream": stream, "call": "reference"})

    def process(self, frame: AudioFrame, stream: str) -> AudioFrame:
        self.frames_seen.append({"stream": stream, "call": "capture"})
        return frame


class _GlobalEcho(_Echo):
    set_stream_active = AECProvider.set_stream_active


async def aec_lifecycle(
    _kit: RoomKit, _harness: Harness, spec: Mapping[str, Any]
) -> dict[str, Any]:
    provider = spec["provider"]
    echo = _GlobalEcho() if provider == "global" else _Echo()
    caps = VoiceCapability.NATIVE_AEC if provider == "native" else VoiceCapability.NONE
    pipeline = AudioPipeline(AudioPipelineConfig(aec=echo), backend_capabilities=caps)
    frame = AudioFrame(data=bytes(2), sample_rate=16000)
    try:
        changes = []
        for index, action in enumerate(spec["actions"], start=1):
            before = len(echo.active_changes)
            stream = action["stream"]
            match action["event"]:
                case "start" | "stop" as event:
                    source = {"source": action["source"]} if "source" in action else {}
                    pipeline.set_aec_active(stream, event == "start", **source)
                case "release":
                    pipeline.release_stream(stream)
                case "reference":
                    pipeline.feed_aec_reference(frame, stream)
                case "input":
                    pipeline.process_inbound_stream(stream, frame)
                case other:
                    raise ValueError(f"Unrecognized echo lifecycle event: {other}")
            changes.extend(
                {"stream": key, "active": edge, "action": index}
                for key, edge in echo.active_changes[before:]
            )
        if spec.get("include_frames"):
            return {"observed": list(echo.frames_seen)}
        return {"observed": changes}
    finally:
        pipeline.close()
