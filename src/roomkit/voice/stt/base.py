"""Speech-to-text provider ABC."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol

from roomkit.voice.base import AudioChunk, TranscriptionResult

if TYPE_CHECKING:
    from roomkit.models.event import AudioContent
    from roomkit.voice.audio_frame import AudioFrame


def diarizes(stt: object) -> bool:
    """Whether ``stt`` claims to label speakers (``supports_diarization``).

    Only an explicit ``True`` counts: a duck-typed provider written before the
    property existed labels nothing, and a mock's auto-created attribute is
    not a claim. Channels that cannot carry labels ask this before accepting a
    provider (RFC §12.2.3).
    """
    return getattr(stt, "supports_diarization", False) is True


def keeps_stream(stt: object) -> bool:
    """Whether a channel in continuous mode keeps ``stt``'s stream across turns.

    A diarizing provider's labels hold within one stream (RFC §12.2.3); a
    provider claiming ``keeps_stream_across_turns`` cuts its own turns within
    one stream (RFC §12.2). Only an explicit ``True`` counts, as for
    :func:`diarizes`.
    """
    return diarizes(stt) or getattr(stt, "keeps_stream_across_turns", False) is True


def requires_stream_end(stt: object) -> bool:
    """Whether only a complete utterance can supply this provider's final text."""
    return getattr(stt, "requires_stream_end", False) is True


class DiarizationSession(Protocol):
    """Recognition state owned by one binding and released with it."""

    async def transcribe(
        self, audio: AudioFrame, *, language: str | None = None
    ) -> TranscriptionResult:
        """Recognize a complete passage using this binding's speaker labels."""
        ...


class STTMode(StrEnum):
    """How a voice channel recognizes speech, independently of reply delivery."""

    AUTO = "auto"
    BATCH = "batch"
    NATIVE = "native"
    ADAPTED = "adapted"


class STTProvider(ABC):
    """Speech-to-text provider."""

    @property
    def name(self) -> str:
        """Provider name (e.g. 'whisper', 'deepgram')."""
        return self.__class__.__name__

    @property
    def supports_streaming(self) -> bool:
        """Whether this provider supports streaming transcription."""
        return False

    @property
    def supports_batch_previews(self) -> bool:
        """Allow automatic repeated recognition of growing PCM16 prefixes.

        Off by default. Each preview can incur compute, traffic or charges.
        A provider that streams directly always uses its own stream in auto mode.
        """
        return False

    @property
    def requires_stream_end(self) -> bool:
        """Whether only a complete recognition of the utterance can confirm a turn.

        Such a stream only previews, and needs local segmentation: a
        :class:`~roomkit.channels.VoiceChannel` stops it when the speech ends
        and recognizes the VAD's segment with ``transcribe``. Its previews
        alone never supply a turn, even if that recognition fails.
        """
        return False

    @property
    def supports_language_override(self) -> bool:
        """Whether ``transcribe`` and ``transcribe_stream`` honour ``language``.

        A provider that answers ``False`` is never handed a per-call
        language: :class:`~roomkit.channels.VoiceChannel` keeps calling it
        with audio only, so an implementation written against the older
        signature keeps working unchanged.
        """
        return False

    @property
    def supports_diarization(self) -> bool:
        """Whether final results say who spoke, in ``TranscriptionResult.segments``.

        Labels are scoped to a stream or an explicitly opened diarization session.
        """
        return False

    @property
    def supports_segmented_diarization(self) -> bool:
        """Whether a fresh session preserves labels across local VAD passages."""
        return False

    def open_diarization_session(self) -> DiarizationSession:
        """Create a fresh label space. The channel submits complete passages in order."""
        raise NotImplementedError("segmented diarization is unsupported")

    @property
    def supports_speech_end(self) -> bool:
        """Whether a continuous stream marks complete utterances with is_speech_end."""
        return False

    @property
    def keeps_stream_across_turns(self) -> bool:
        """Whether one stream carries turn after turn, with a final for each.

        A channel in continuous mode then keeps the stream open across turns
        instead of opening one per turn (RFC §12.2). A provider whose model
        cuts the turns and whose text trails its turn events (Voxtral) needs
        it: on a stream per turn, a turn started soon after the last one is
        sent half to each stream, and split. A diarizing provider's stream is
        kept whatever this says.
        """
        return False

    @abstractmethod
    async def transcribe(
        self,
        audio: AudioContent | AudioChunk | AudioFrame,
        *,
        language: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe complete audio to text.

        Args:
            audio: Audio content (URL), raw audio chunk, or audio frame.
            language: Language for this call only, overriding the provider's
                configuration. Honoured when :attr:`supports_language_override`
                is true; a caller must not pass it otherwise.

        Returns:
            TranscriptionResult with text and metadata. ``language`` on the
            result is what the provider reports, never an echo of the request.
        """
        ...

    async def transcribe_stream(
        self,
        audio_stream: AsyncIterator[AudioChunk],
        *,
        language: str | None = None,
    ) -> AsyncIterator[TranscriptionResult]:
        """Stream transcription with partial results.

        Override for providers that support streaming.
        Default: buffers all audio and returns single result.

        Args:
            audio_stream: Audio chunks; the stream ends when it is exhausted.
            language: Language for this stream only — see :meth:`transcribe`.
                A language is fixed for the life of a stream: a change takes
                effect on the next stream the caller opens.
        """
        chunks: list[AudioChunk] = []
        async for chunk in audio_stream:
            chunks.append(chunk)

        # Combine chunks and transcribe
        combined = AudioChunk(
            data=b"".join(c.data for c in chunks),
            sample_rate=chunks[0].sample_rate if chunks else 16000,
        )
        # Only a provider that declares the override is ever given one; a
        # subclass on the older ``transcribe`` signature is still called as
        # before.
        if language is None:
            result = await self.transcribe(combined)
        else:
            result = await self.transcribe(combined, language=language)
        yield TranscriptionResult(
            text=result.text,
            is_final=True,
            confidence=result.confidence,
            language=result.language,
        )

    async def warmup(self) -> None:  # noqa: B027
        """Pre-load models so the first call is fast. Override in subclasses."""

    async def close(self) -> None:  # noqa: B027
        """Release resources. Override in subclasses if needed."""
