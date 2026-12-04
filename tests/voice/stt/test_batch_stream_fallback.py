"""The default streaming adapter preserves the Python STT batch contract."""

from collections.abc import AsyncIterator

import pytest

from roomkit.models.event import AudioContent
from roomkit.voice import AudioChunk, AudioFrame, SpeakerSegment, STTProvider, TranscriptionResult


@pytest.mark.parametrize("blocks", [[], [b"ab", b"cd"]], ids=["empty", "two_chunks"])
async def test_batch_stream_joins_audio_and_yields_one_final_text_result(
    blocks: list[bytes],
) -> None:
    seen = []

    class Batch(STTProvider):
        @property
        def supports_language_override(self) -> bool:
            return True

        async def transcribe(
            self, audio: AudioContent | AudioChunk | AudioFrame, *, language: str | None = None
        ) -> TranscriptionResult:
            assert isinstance(audio, AudioChunk)
            seen.append(audio.data)
            assert audio.data == b"".join(blocks)
            assert audio.sample_rate == (24000 if blocks else 16000)
            assert language == "fr"
            return TranscriptionResult(
                "hello",
                is_final=False,
                confidence=0.9,
                language="en",
                is_speech_start=True,
                segments=[SpeakerSegment("A", "hello")],
            )

    async def audio() -> AsyncIterator[AudioChunk]:
        for index, block in enumerate(blocks):
            yield AudioChunk(data=block, sample_rate=24000 if index == 0 else 48000)

    results = [result async for result in Batch().transcribe_stream(audio(), language="fr")]
    assert seen == [b"".join(blocks)]
    assert results == [TranscriptionResult("hello", confidence=0.9, language="en")]
