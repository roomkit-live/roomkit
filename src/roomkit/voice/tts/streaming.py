"""Adapt approved sentences to complete-text synthesis (RFC §12.2)."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING

from roomkit.voice.base import AudioChunk, require_pcm16
from roomkit.voice.tts.base import TTSProvider

if TYPE_CHECKING:
    from roomkit.models.event import AudioContent
    from roomkit.voice.tts.context import TTSContext, TTSContextLevel
    from roomkit.voice.voices import DialogueTurn, VoiceInfo


@asynccontextmanager
async def _closing(stream: AsyncIterator[object]) -> AsyncGenerator[None]:
    """An AsyncIterator need not be an async generator."""
    try:
        yield
    finally:
        close = getattr(stream, "aclose", None)
        if close is not None:
            await close()


class StreamingTTSAdapter(TTSProvider):
    """Consume one approved sentence at a time. Each may incur a provider charge.

    VoiceChannel already splits and filters the input. There is no speculative
    synthesis, and closing the output closes both input and active audio.
    """

    def __init__(self, provider: TTSProvider) -> None:
        if getattr(provider, "supports_streaming_input", False) is True:
            raise ValueError("adapted TTS requires a provider without streaming text input")
        self._provider = provider

    @property
    def supports_streaming_input(self) -> bool:
        return True

    async def synthesize_stream_input(
        self,
        text_stream: AsyncIterator[str],
        *,
        voice: str | None = None,
        context: TTSContext | None = None,
    ) -> AsyncIterator[AudioChunk]:
        end_marker: AudioChunk | None = None
        async with _closing(text_stream):
            async for sentence in text_stream:
                sentence = sentence.strip()
                if not sentence:
                    continue
                audio = self.synthesize_stream(sentence, voice=voice, context=context)
                size = 0
                async with _closing(audio):
                    async for chunk in audio:
                        if not chunk.data:
                            continue
                        require_pcm16(chunk, self.name)
                        if chunk.sample_rate <= 0 or chunk.channels <= 0:
                            raise ValueError("Invalid TTS sample rate or channel count")
                        if end_marker is None:
                            end_marker = replace(chunk, data=b"", is_final=True, timestamp_ms=None)
                        elif (chunk.sample_rate, chunk.channels) != (
                            end_marker.sample_rate,
                            end_marker.channels,
                        ):
                            raise ValueError(
                                "TTS sample rate or channel count changed during a reply"
                            )
                        size += len(chunk.data)
                        yield replace(chunk, is_final=False) if chunk.is_final else chunk
                if end_marker and size % (2 * end_marker.channels):
                    raise ValueError("Incomplete TTS PCM16 sample frame")
        if end_marker:
            yield end_marker

    async def synthesize(self, text: str, *, voice: str | None = None) -> AudioContent:
        return await self._provider.synthesize(text, voice=voice)

    def synthesize_stream(
        self, text: str, *, voice: str | None = None, context: TTSContext | None = None
    ) -> AsyncIterator[AudioChunk]:
        if context is None:
            return self._provider.synthesize_stream(text, voice=voice)
        return self._provider.synthesize_stream(text, voice=voice, context=context)

    @property
    def name(self) -> str:
        return self._provider.name

    @property
    def _wrapped(self) -> tuple[TTSProvider, ...]:
        """The synthesizer this adapter drives, which the channel instruments too."""
        return (self._provider,)

    @property
    def default_voice(self) -> str | None:
        return self._provider.default_voice

    @property
    def max_dialogue_speakers(self) -> int:
        return self._provider.max_dialogue_speakers

    @property
    def context_level(self) -> TTSContextLevel:
        return self._provider.context_level

    async def list_voices(
        self,
        *,
        language: str | None = None,
        gender: str | None = None,
        query: str | None = None,
    ) -> list[VoiceInfo]:
        return await self._provider.list_voices(language=language, gender=gender, query=query)

    @property
    def supports_dialogue_streaming(self) -> bool:
        """Accept both complete and incremental scripts for a streaming mix (RFC §12.2)."""
        return self._provider.supports_dialogue_streaming

    def synthesize_dialogue_stream(
        self, turns: Sequence[DialogueTurn], voices: Mapping[str, str]
    ) -> AsyncIterator[AudioChunk]:
        return self._provider.synthesize_dialogue_stream(turns, voices)

    def synthesize_dialogue_stream_input(
        self, turns: AsyncIterator[DialogueTurn], voices: Mapping[str, str]
    ) -> AsyncIterator[AudioChunk]:
        return self._provider.synthesize_dialogue_stream_input(turns, voices)

    async def synthesize_dialogue(
        self, turns: Sequence[DialogueTurn], voices: Mapping[str, str]
    ) -> AudioContent:
        return await self._provider.synthesize_dialogue(turns, voices)

    def release_context(self, context_id: str) -> None:
        self._provider.release_context(context_id)

    async def warmup(self) -> None:
        await self._provider.warmup()

    async def close(self) -> None:
        await self._provider.close()
