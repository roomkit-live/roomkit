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

    @property
    def supports_language_override(self) -> bool:
        return True

    async def transcribe(
        self, audio: AudioContent | AudioChunk | AudioFrame, *, language: str | None = None
    ) -> TranscriptionResult:
        return self.reply


async def transcribe_stream(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    recognizer = _BatchRecognizer(spec["reply"])

    async def audio() -> AsyncIterator[AudioChunk]:
        yield AudioChunk(data=bytes(640))

    results = [
        result
        async for result in recognizer.transcribe_stream(audio(), language=spec.get("language"))
    ]
    return {
        "languages": [result.language for result in results if result.is_final],
        "results": [
            {"is_final": result.is_final, "is_speech_end": result.is_speech_end}
            for result in results
        ],
    }
