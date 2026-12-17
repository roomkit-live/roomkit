"""Provisional speech recognition for a provider that transcribes complete audio."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from roomkit.core.task_utils import cancel_and_wait
from roomkit.voice.audio_frame import AudioFrame
from roomkit.voice.base import AudioChunk, TranscriptionResult, require_pcm16
from roomkit.voice.stt.base import STTProvider, diarizes, requires_stream_end

if TYPE_CHECKING:
    from roomkit.models.event import AudioContent

logger = logging.getLogger("roomkit.voice.stt.streaming")


@dataclass(frozen=True)
class StreamingSTTConfig:
    """Audio durations for one utterance, in milliseconds."""

    interval_ms: int = 600
    """Minimum new audio between prefix decodes. A native preview sets its own pace."""
    max_segment_ms: int = 30_000
    """Stop recording and previewing past this much audio, before copying the
    excess. The stream then refuses its own final pass: only a complete pass
    of the whole utterance, as a voice channel makes, can confirm it."""

    def __post_init__(self) -> None:
        for name in ("interval_ms", "max_segment_ms"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


def _check_pcm(audio: AudioChunk | AudioFrame) -> None:
    """Refuse audio that is not complete PCM16 frames."""
    if isinstance(audio, AudioChunk):
        require_pcm16(audio, "StreamingSTTAdapter")
    elif audio.sample_width != 2:
        raise ValueError("StreamingSTTAdapter expects PCM16")
    if (
        not 1 <= audio.sample_rate <= 192_000
        or audio.channels not in (1, 2)
        or len(audio.data) % (2 * audio.channels)
    ):
        raise ValueError("Expected complete mono or stereo PCM16 frames at 1 to 192000 Hz")


async def _end_decode(decode: asyncio.Task[TranscriptionResult] | None, *, cut: bool) -> None:
    """Have the prefix decode a stopped preview leaves behind end.

    Once the input ended or failed, it runs to its end, never beside the
    next decode: in a worker thread it could not be stopped. A *cut* stream,
    cancelled or closed, cuts it; so does a cancellation that reaches the
    caller while it waits, which is then raised.
    """
    if decode is None:
        return
    if cut:
        decode.cancel()
    cancelled: asyncio.CancelledError | None = None
    while not decode.done():
        try:
            await asyncio.wait({decode})
        except asyncio.CancelledError as exc:
            cancelled = cancelled or exc
            decode.cancel()
    if not decode.cancelled() and (error := decode.exception()) is not None:
        logger.debug("An abandoned STT preview failed: %s", error)
    if cancelled is not None:
        raise cancelled


class _Utterance:
    """One bounded recording shared by the input and preview tasks."""

    def __init__(self, config: StreamingSTTConfig) -> None:
        self.config = config
        self.pcm = bytearray()
        self.first: AudioChunk | None = None
        self.updated = asyncio.Event()
        self.ready = asyncio.Event()
        self.latest: TranscriptionResult | None = None
        self.ended = False
        self.decoding: asyncio.Task[TranscriptionResult] | None = None
        """The latest prefix decode, which runs to its end once started."""
        self.overflowed = False
        """The utterance ran past ``max_segment_ms``: recorded and previewed no more."""

    def _append(self, chunk: AudioChunk) -> None:
        _check_pcm(chunk)
        if self.first is None:
            self.first = replace(chunk, data=b"")
        if (chunk.sample_rate, chunk.channels) != (self.first.sample_rate, self.first.channels):
            raise ValueError("Cannot change sample rate or channels within an STT utterance")
        frames = (len(self.pcm) + len(chunk.data)) // (2 * chunk.channels)
        if self.overflowed or frames * 1000 > self.config.max_segment_ms * chunk.sample_rate:
            # The speech goes on: the recording stops, before copying the
            # excess, and so do the previews. Only a complete pass of the
            # utterance elsewhere, a voice channel's, can confirm it.
            self.overflowed = True
            return
        self.pcm.extend(chunk.data)
        self.updated.set()

    async def read(self, source: AsyncIterator[AudioChunk]) -> None:
        try:
            async for chunk in source:
                if chunk.data:
                    self._append(chunk)
                if chunk.is_final:
                    break
        finally:
            self.ended = True
            self.ready.set()

    async def chunks(self, *, prefixes: bool) -> AsyncIterator[AudioChunk]:
        # One cursor, no queue of snapshots. A slow recognizer skips directly
        # to the newest audio as soon as it is ready for another pass.
        offset = 0
        while not self.ended:
            await self.updated.wait()
            self.updated.clear()
            first = self.first
            if self.ended or first is None:
                return
            frames = (len(self.pcm) - offset) // (2 * first.channels)
            if prefixes and frames * 1000 < first.sample_rate * self.config.interval_ms:
                continue
            start = 0 if prefixes else offset
            stamp = first.timestamp_ms
            if stamp is not None:
                stamp += start * 1000 // (first.sample_rate * 2 * first.channels)
            offset = len(self.pcm)
            yield replace(first, data=bytes(memoryview(self.pcm)[start:]), timestamp_ms=stamp)


class StreamingSTTAdapter(STTProvider):
    """Turn a batch recognizer into a streaming STT for bounded utterances.

    By default the provider re-reads growing prefixes. An optional streaming
    provider can supply the previews instead. Only a complete recognition of
    the utterance is a final transcript: in a VoiceChannel, which segments it
    with its local VAD, the channel stops the previews when the speech ends
    and recognizes the segment with :meth:`transcribe`. The adapter owns and
    closes both providers.
    """

    def __init__(
        self,
        provider: STTProvider,
        *,
        preview: STTProvider | None = None,
        config: StreamingSTTConfig | None = None,
    ) -> None:
        if diarizes(provider):
            raise ValueError("StreamingSTTAdapter cannot preserve diarization across utterances")
        if preview is provider or (
            preview is not None
            and (not preview.supports_streaming or requires_stream_end(preview))
        ):
            raise ValueError("preview must be a separate native streaming STT provider")
        self._provider = provider
        self._preview = preview
        self._config = config or StreamingSTTConfig()
        self._closed = False

    @property
    def name(self) -> str:
        return self._provider.name

    @property
    def _wrapped(self) -> tuple[STTProvider, ...]:
        """The recognizers this adapter drives, which the channel instruments too."""
        return (self._provider,) if self._preview is None else (self._provider, self._preview)

    @property
    def supports_streaming(self) -> bool:
        return True

    @property
    def requires_stream_end(self) -> bool:
        return True

    @property
    def supports_language_override(self) -> bool:
        return getattr(self._provider, "supports_language_override", False) is True and (
            self._preview is None
            or getattr(self._preview, "supports_language_override", False) is True
        )

    def _kwargs(self, language: str | None) -> dict[str, str]:
        if language is None:
            return {}
        if not self.supports_language_override:
            raise ValueError("All STT providers must support a per-call language override")
        return {"language": language}

    async def transcribe(
        self, audio: AudioContent | AudioChunk | AudioFrame, *, language: str | None = None
    ) -> TranscriptionResult:
        if isinstance(audio, (AudioChunk, AudioFrame)):
            _check_pcm(audio)
        result = await self._provider.transcribe(audio, **self._kwargs(language))
        if not result.is_final:
            raise ValueError("The batch STT provider did not return a final transcript")
        return result

    async def _prefixes(
        self, turn: _Utterance, kwargs: dict[str, str]
    ) -> AsyncIterator[TranscriptionResult]:
        async for chunk in turn.chunks(prefixes=True):
            # Shielded: a decode in a worker thread cannot be stopped, so a
            # stopped preview lets it end rather than run beside the next one.
            turn.decoding = asyncio.create_task(
                self._provider.transcribe(chunk, **kwargs), name="stt_prefix_decode"
            )
            yield await asyncio.shield(turn.decoding)

    async def _previews(self, turn: _Utterance, kwargs: dict[str, str]) -> None:
        if turn.ended:
            return
        last = ""
        try:
            results = (
                self._prefixes(turn, kwargs)
                if self._preview is None
                else self._preview.transcribe_stream(turn.chunks(prefixes=False), **kwargs)
            )
            async for result in results:
                text = result.text.strip()
                if text and text != last:
                    # A native preview may signal endpoints or finals of its own.
                    # Only text, confidence and detected language are provisional.
                    turn.latest = TranscriptionResult(
                        text=result.text,
                        is_final=False,
                        confidence=result.confidence,
                        language=result.language,
                    )
                    turn.ready.set()
                    last = text
        except Exception:
            logger.warning("STT preview failed, continuing with full audio", exc_info=True)

    async def transcribe_stream(
        self, audio_stream: AsyncIterator[AudioChunk], *, language: str | None = None
    ) -> AsyncIterator[TranscriptionResult]:
        kwargs = self._kwargs(language)
        turn = _Utterance(self._config)
        reader = asyncio.create_task(turn.read(audio_stream))
        preview = asyncio.create_task(self._previews(turn, kwargs))
        cut = False
        try:
            while not turn.ended:
                await turn.ready.wait()
                turn.ready.clear()
                if not turn.ended and turn.latest is not None:
                    yield turn.latest
            await reader  # Propagate input failures before attempting a final.
        except (asyncio.CancelledError, GeneratorExit):
            cut = True  # Cancelled or closed: nothing waits for a decode under way.
            raise
        finally:
            try:
                await cancel_and_wait(reader, preview, log_errors_to=logger)
            except asyncio.CancelledError:
                cut = True  # Cancelled while its tasks stopped: the same.
                raise
            finally:
                await _end_decode(turn.decoding, cut=cut)
        if turn.overflowed:
            raise ValueError("STT utterance exceeds max_segment_ms")
        if turn.first is not None:
            audio = replace(turn.first, data=bytes(turn.pcm), is_final=True)
            yield await self.transcribe(audio, language=language)

    async def warmup(self) -> None:
        await self._provider.warmup()
        if self._preview is not None:
            await self._preview.warmup()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._preview is not None:
                await self._preview.close()
        finally:
            await self._provider.close()
