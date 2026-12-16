"""sherpa-onnx speech-to-text provider."""

from __future__ import annotations

import asyncio
import logging
import math
import struct
import threading
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from roomkit.local_models import SHERPA_ONNX_STT, FromLocalModel
from roomkit.telemetry.redaction import redact
from roomkit.voice.base import AudioChunk, TranscriptionResult
from roomkit.voice.stt.base import STTProvider

if TYPE_CHECKING:
    from roomkit.models.event import AudioContent
    from roomkit.voice.audio_frame import AudioFrame

logger = logging.getLogger(__name__)

# Modes whose models transcribe a whole utterance, never a stream.
_OFFLINE_MODES = ("whisper", "moonshine")


@dataclass
class SherpaOnnxSTTConfig(FromLocalModel):
    """Configuration for the sherpa-onnx STT provider.

    For a downloaded local model, :meth:`from_local_model` fills in the paths:
    ``SherpaOnnxSTTConfig.from_local_model("zipformer-en-2023-06-26")``.

    Attributes:
        mode: Recognition mode — ``"transducer"``, ``"whisper"`` or
            ``"moonshine"`` (Moonshine v2: an encoder and a merged decoder,
            ``.ort`` files). Whisper and Moonshine transcribe each utterance
            once it ends.
        tokens: Path to ``tokens.txt``.
        encoder: Path to encoder ``.onnx`` (or ``.ort``) model.
        decoder: Path to decoder ``.onnx`` (or ``.ort``) model.
        joiner: Path to joiner ``.onnx`` model (transducer only).
        model_type: Model type hint for sherpa-onnx (e.g.
            ``"nemo_transducer"`` for NeMo TDT/transducer models).
            When set, the model is treated as offline-only (no streaming).
        language: Language code (Whisper only).
        stream_language: Language a multilingual streaming transducer is
            told on each stream (Nemotron 3.5: ``"fr"``, ``"en"``,
            ``"auto"``...). Empty, no language is set, which a model with
            one language needs. Set, a per-call ``language`` overrides it.
        task: Whisper task — ``"transcribe"`` (default) or ``"translate"``
            (translates to English).
        sample_rate: Expected audio sample rate.
        num_threads: Number of CPU threads for inference.
        provider: ONNX execution provider (``"cpu"`` or ``"cuda"``).
        enable_endpoint_detection: Enable sherpa-onnx endpoint detection.
            Enabled by default.  When VAD drives the stream lifecycle the
            VAD fires first (its silence threshold is shorter), so this
            is harmless in a pipeline and useful for standalone use.
        rule1_min_trailing_silence: Endpoint rule 1 — minimum trailing
            silence (seconds) after speech to trigger endpoint.
        rule2_min_trailing_silence: Endpoint rule 2 — minimum trailing
            silence (seconds) after speech with decoded text.
        rule3_min_utterance_length: Endpoint rule 3 — minimum utterance
            length (seconds) to trigger endpoint regardless of silence.
        tail_padding_s: Silence (seconds) fed to a streaming transducer
            before ``input_finished()``.  The model holds its last frames in
            its lookahead and decodes them only with audio behind them, so
            without it the last words are cut ("Hello" -> "Hell").  Must be
            a finite number >= 0; ``0`` disables it.
    """

    mode: str = "transducer"
    tokens: str = ""
    encoder: str = ""
    decoder: str = ""
    joiner: str = ""
    model_type: str = ""
    language: str = "en"
    stream_language: str = ""
    task: str = "transcribe"
    sample_rate: int = 16000
    num_threads: int = 2
    provider: str = "cpu"
    enable_endpoint_detection: bool = True
    rule1_min_trailing_silence: float = 2.4
    rule2_min_trailing_silence: float = 1.2
    rule3_min_utterance_length: float = 20.0
    tail_padding_s: float = 0.66

    local_model_kind: ClassVar[str] = SHERPA_ONNX_STT


def _pcm_s16le_to_float32(data: bytes) -> list[float]:
    """Convert PCM signed 16-bit little-endian bytes to float32 list in [-1, 1]."""
    n_samples = len(data) // 2
    samples = struct.unpack(f"<{n_samples}h", data[: n_samples * 2])
    return [s / 32768.0 for s in samples]


class SherpaOnnxSTTProvider(STTProvider):
    """Speech-to-text provider using sherpa-onnx.

    Supports transducer models for both streaming and batch recognition,
    and Whisper models for batch recognition only.
    """

    def __init__(self, config: SherpaOnnxSTTConfig) -> None:
        try:
            import sherpa_onnx  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "sherpa-onnx is required for SherpaOnnxSTTProvider. "
                "Install it with: pip install roomkit[sherpa-onnx]"
            ) from exc
        if not math.isfinite(config.tail_padding_s) or config.tail_padding_s < 0:
            raise ValueError(
                f"tail_padding_s must be a finite number >= 0, got {config.tail_padding_s!r}"
            )
        self._config = config
        self._sherpa = __import__("sherpa_onnx")
        self._online_recognizer: Any = None
        self._offline_recognizer: Any = None
        # Two first calls at once must not each load the model.
        self._load_lock = threading.Lock()

    @property
    def name(self) -> str:
        return "SherpaOnnxSTT"

    @property
    def supports_language_override(self) -> bool:
        # Only a model told its language per stream can take one per call.
        return bool(self._config.stream_language)

    @property
    def supports_batch_previews(self) -> bool:
        """Offline recognizers can decode independent local PCM prefixes."""
        return not self.supports_streaming

    @property
    def supports_streaming(self) -> bool:
        # NeMo TDT models are offline-only (no streaming support).
        if self._config.model_type:
            return False
        return self._config.mode == "transducer"

    def _online_stream(self, recognizer: Any, language: str | None) -> Any:
        """A new stream of the online recognizer, told its language if it reads one."""
        stream = recognizer.create_stream()
        if self._config.stream_language:
            stream.set_option("language", language or self._config.stream_language)
        return stream

    def _finish(self, stream: Any, sample_rate: int) -> None:
        """End a streaming transducer's input, tail padding first."""
        n = int(self._config.tail_padding_s * sample_rate)
        if n > 0:
            stream.accept_waveform(sample_rate, [0.0] * n)
        stream.input_finished()

    def _get_online_recognizer(self) -> Any:
        """Lazily create the OnlineRecognizer, once. Blocking: call it off the loop."""
        with self._load_lock:
            if self._online_recognizer is None:
                self._online_recognizer = self._load_online_recognizer()
        return self._online_recognizer

    def _get_offline_recognizer(self) -> Any:
        """Lazily create the OfflineRecognizer, once. Blocking: call it off the loop."""
        with self._load_lock:
            if self._offline_recognizer is None:
                self._offline_recognizer = self._load_offline_recognizer()
        return self._offline_recognizer

    async def _online(self) -> Any:
        """The OnlineRecognizer, loaded in a worker thread on first use: on the
        event loop, reading the model would stall every session until done."""
        if self._online_recognizer is not None:
            return self._online_recognizer
        return await asyncio.to_thread(self._get_online_recognizer)

    async def _offline(self) -> Any:
        """The OfflineRecognizer, loaded in a worker thread on first use."""
        if self._offline_recognizer is not None:
            return self._offline_recognizer
        return await asyncio.to_thread(self._get_offline_recognizer)

    def _load_online_recognizer(self) -> Any:
        """Create an OnlineRecognizer for streaming (transducer only)."""
        cfg = self._config
        return self._sherpa.OnlineRecognizer.from_transducer(
            tokens=cfg.tokens,
            encoder=cfg.encoder,
            decoder=cfg.decoder,
            joiner=cfg.joiner,
            num_threads=cfg.num_threads,
            sample_rate=cfg.sample_rate,
            feature_dim=80,
            provider=cfg.provider,
            enable_endpoint_detection=cfg.enable_endpoint_detection,
            rule1_min_trailing_silence=cfg.rule1_min_trailing_silence,
            rule2_min_trailing_silence=cfg.rule2_min_trailing_silence,
            rule3_min_utterance_length=cfg.rule3_min_utterance_length,
        )

    def _load_offline_recognizer(self) -> Any:
        """Create an OfflineRecognizer for batch transcription."""
        cfg = self._config
        if cfg.mode == "whisper":
            return self._sherpa.OfflineRecognizer.from_whisper(
                encoder=cfg.encoder,
                decoder=cfg.decoder,
                tokens=cfg.tokens,
                language=cfg.language,
                task=cfg.task,
                num_threads=cfg.num_threads,
                provider=cfg.provider,
            )
        if cfg.mode == "moonshine":
            return self._sherpa.OfflineRecognizer.from_moonshine_v2(
                encoder=cfg.encoder,
                decoder=cfg.decoder,
                tokens=cfg.tokens,
                num_threads=cfg.num_threads,
                provider=cfg.provider,
            )
        kwargs: dict[str, Any] = dict(
            encoder=cfg.encoder,
            decoder=cfg.decoder,
            joiner=cfg.joiner,
            tokens=cfg.tokens,
            num_threads=cfg.num_threads,
            sample_rate=cfg.sample_rate,
            feature_dim=80,
            provider=cfg.provider,
        )
        if cfg.model_type:
            kwargs["model_type"] = cfg.model_type
        return self._sherpa.OfflineRecognizer.from_transducer(**kwargs)

    async def warmup(self) -> None:
        """Pre-load the recognizer model (CUDA init can be slow)."""
        if self._config.mode == "transducer" and not self._config.model_type:
            await self._online()
        else:
            await self._offline()
        logger.info("STT model warmed up (mode=%s)", self._config.mode)

    async def transcribe(
        self,
        audio: AudioContent | AudioChunk | AudioFrame,
        *,
        language: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe complete audio.

        For transducer mode, uses the OnlineRecognizer (feeds all audio then
        reads the result).  For Whisper and Moonshine, the OfflineRecognizer.

        Args:
            audio: Audio content or raw audio chunk (PCM S16LE expected).

        Returns:
            TranscriptionResult with text.
        """
        if hasattr(audio, "url"):
            raise ValueError(
                "SherpaOnnxSTTProvider does not support URL-based AudioContent. "
                "Provide raw AudioChunk data instead."
            )

        samples = _pcm_s16le_to_float32(audio.data)
        sample_rate = getattr(audio, "sample_rate", self._config.sample_rate)

        if self._config.mode == "transducer" and not self._config.model_type:
            recognizer = await self._online()

            def _run() -> str:
                stream = self._online_stream(recognizer, language)
                stream.accept_waveform(sample_rate, samples)
                self._finish(stream, sample_rate)
                n = 0
                while recognizer.is_ready(stream):
                    recognizer.decode_stream(stream)
                    n += 1
                logger.debug("Transducer transcribe: %d decode steps", n)
                return str(recognizer.get_result(stream)).strip()
        else:
            recognizer = await self._offline()

            def _run() -> str:
                stream = recognizer.create_stream()
                stream.accept_waveform(sample_rate, samples)
                recognizer.decode_stream(stream)
                return str(stream.result.text.strip())

        t0 = time.monotonic()
        text = await asyncio.to_thread(_run)
        inference_ms = (time.monotonic() - t0) * 1000

        from roomkit.telemetry.noop import NoopTelemetryProvider

        telemetry = getattr(self, "_telemetry", None) or NoopTelemetryProvider()
        telemetry.record_metric(
            "roomkit.stt.inference_ms",
            inference_ms,
            unit="ms",
            attributes={"provider": "sherpa_onnx", "mode": self._config.mode},
        )
        return TranscriptionResult(text=text)

    async def transcribe_stream(
        self,
        audio_stream: AsyncIterator[AudioChunk],
        *,
        language: str | None = None,
    ) -> AsyncIterator[TranscriptionResult]:
        """Stream transcription with partial results using OnlineRecognizer.

        Only supported for transducer mode. Whisper and Moonshine raise ValueError.

        Args:
            audio_stream: Async iterator of audio chunks.

        Yields:
            TranscriptionResult with partial and final transcripts.
        """
        if self._config.mode in _OFFLINE_MODES:
            raise ValueError(
                f"Streaming transcription is not supported for {self._config.mode} mode. "
                "Use transcribe() for batch recognition instead."
            )

        recognizer = await self._online()
        stream = self._online_stream(recognizer, language)
        last_text = ""
        sample_rate = self._config.sample_rate

        async for chunk in audio_stream:
            if chunk.data:
                samples = _pcm_s16le_to_float32(chunk.data)
                sample_rate = chunk.sample_rate or self._config.sample_rate

                def _feed_and_decode(
                    s: Any = stream, sr: int = sample_rate, sa: list[float] = samples
                ) -> None:
                    s.accept_waveform(sr, sa)
                    while recognizer.is_ready(s):
                        recognizer.decode_stream(s)

                await asyncio.to_thread(_feed_and_decode)

                text = str(recognizer.get_result(stream)).strip()
                if text and text != last_text:
                    is_endpoint = recognizer.is_endpoint(stream)
                    if is_endpoint:
                        logger.debug("STT stream endpoint: text=%s", redact(text))
                    else:
                        logger.debug("STT stream partial: text=%s", redact(text))
                    yield TranscriptionResult(
                        text=text,
                        is_final=is_endpoint,
                    )
                    if is_endpoint:
                        recognizer.reset(stream)
                    last_text = text if not is_endpoint else ""

            if chunk.is_final:
                break

        # Finalize: signal end-of-audio so the recognizer flushes any
        # buffered results (critical for short utterances where
        # is_endpoint never fired during streaming).
        def _finalize(s: Any = stream, sr: int = sample_rate) -> str:
            self._finish(s, sr)
            while recognizer.is_ready(s):
                recognizer.decode_stream(s)
            return str(recognizer.get_result(s)).strip()

        final_text = await asyncio.to_thread(_finalize)
        logger.debug(
            "STT stream finalize: text=%s last_text=%s",
            redact(final_text),
            redact(last_text),
        )
        if final_text:
            yield TranscriptionResult(text=final_text, is_final=True)
