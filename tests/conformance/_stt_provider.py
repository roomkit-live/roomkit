"""Exercise the public batch recognizer's inherited streaming interface (RFC §12.2)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from typing import TYPE_CHECKING, Any

from roomkit.voice import AudioChunk, AudioFrame, STTProvider, TranscriptionResult

if TYPE_CHECKING:
    from roomkit import RoomKit
    from roomkit.models.event import AudioContent
    from tests.conformance._harness import Harness


class _BatchRecognizer(STTProvider):
    def __init__(self, reply: Mapping[str, Any]) -> None:
        self.reply = TranscriptionResult(**reply)
        self.calls: list[dict[str, Any]] = []

    @property
    def supports_language_override(self) -> bool:
        return True

    async def transcribe(
        self, audio: AudioContent | AudioChunk | AudioFrame, *, language: str | None = None
    ) -> TranscriptionResult:
        assert isinstance(audio, AudioChunk)
        self.calls.append(
            {"pcm_hex": audio.data.hex(), "sample_rate": audio.sample_rate, "language": language}
        )
        return self.reply


async def stream_to_batch(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    recognizer = _BatchRecognizer(spec["reply"])

    async def chunks() -> AsyncIterator[AudioChunk]:
        for chunk in spec["chunks"]:
            yield AudioChunk(
                data=bytes.fromhex(chunk["pcm_hex"]), sample_rate=chunk["sample_rate"]
            )

    results = [
        {
            "text": result.text,
            "is_final": result.is_final,
            "confidence": result.confidence,
            "language": result.language,
        }
        async for result in recognizer.transcribe_stream(chunks(), language=spec.get("language"))
    ]
    return {"calls": recognizer.calls, "results": results}
