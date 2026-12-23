"""Tests for sherpa-onnx TTS provider."""

from __future__ import annotations

import asyncio
import struct
import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from roomkit.voice.base import AudioChunk
from tests.private_module import load_private_copy

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_pcm_s16le(samples: list[float]) -> bytes:
    """Encode float32 samples as PCM S16LE bytes (test helper)."""
    int_samples = [int(max(-1.0, min(1.0, s)) * 32767) for s in samples]
    return struct.pack(f"<{len(int_samples)}h", *int_samples)


def _mock_sherpa_module() -> MagicMock:
    """Create a MagicMock that stands in for the sherpa_onnx module."""
    mod = MagicMock()
    return mod


# ---------------------------------------------------------------------------
# TTS tests
# ---------------------------------------------------------------------------


class TestSherpaOnnxTTSProvider:
    def _make_provider(self, sherpa_mock: MagicMock, **config_kwargs: Any) -> Any:
        fakes = {"sherpa_onnx": sherpa_mock}
        with patch.dict("sys.modules", fakes):
            tts_mod = load_private_copy("roomkit.voice.tts.sherpa_onnx", fakes)

            cfg = tts_mod.SherpaOnnxTTSConfig(**config_kwargs)
            provider = tts_mod.SherpaOnnxTTSProvider(cfg)
            provider._sherpa = sherpa_mock
            return provider

    @pytest.mark.asyncio
    async def test_synthesize_returns_audio_content(self) -> None:
        sherpa = _mock_sherpa_module()
        tts_mock = MagicMock()
        audio_result = SimpleNamespace(samples=[0.1, -0.2, 0.3], sample_rate=22050)
        tts_mock.generate.return_value = audio_result
        sherpa.OfflineTts.return_value = tts_mock

        provider = self._make_provider(
            sherpa,
            model="model.onnx",
            tokens="tokens.txt",
        )

        result = await provider.synthesize("Hello world")

        assert result.type == "audio"
        assert result.url.startswith("data:audio/wav;base64,")
        assert result.mime_type == "audio/wav"
        assert result.transcript == "Hello world"
        assert result.duration_seconds is not None
        tts_mock.generate.assert_called_once()

    @pytest.mark.asyncio
    async def test_voice_override(self) -> None:
        sherpa = _mock_sherpa_module()
        tts_mock = MagicMock()
        audio_result = SimpleNamespace(samples=[0.0], sample_rate=22050)
        tts_mock.generate.return_value = audio_result
        sherpa.OfflineTts.return_value = tts_mock

        provider = self._make_provider(
            sherpa,
            model="model.onnx",
            tokens="tokens.txt",
            speaker_id=0,
        )

        await provider.synthesize("Hi", voice="5")

        call_kwargs = tts_mock.generate.call_args
        assert call_kwargs[1]["sid"] == 5

    def test_default_voice(self) -> None:
        sherpa = _mock_sherpa_module()
        provider = self._make_provider(
            sherpa,
            model="model.onnx",
            tokens="tokens.txt",
            speaker_id=3,
        )
        assert provider.default_voice == "3"

    @pytest.mark.asyncio
    async def test_a_voice_is_named_per_synthesis(self) -> None:
        sherpa = _mock_sherpa_module()
        tts_mock = MagicMock()
        tts_mock.generate.return_value = SimpleNamespace(samples=[0.0], sample_rate=24000)
        sherpa.OfflineTts.return_value = tts_mock
        provider = self._make_provider(
            sherpa,
            model="model.onnx",
            tokens="tokens.txt",
            voice_names=("af_alloy", "af_aoede", "af_bella", "af_heart"),
        )

        await provider.synthesize("Hi", voice="af_heart")
        assert tts_mock.generate.call_args[1]["sid"] == 3

        async for _chunk in provider.synthesize_stream("Hi", voice="af_bella"):
            pass
        assert tts_mock.generate.call_args[1]["sid"] == 2

    def test_default_voice_reads_as_its_name(self) -> None:
        provider = self._make_provider(
            _mock_sherpa_module(),
            model="model.onnx",
            tokens="tokens.txt",
            speaker_id=1,
            voice_names=("amy", "ben"),
        )
        assert provider.default_voice == "ben"

    @pytest.mark.asyncio
    async def test_an_unknown_voice_name_is_refused(self) -> None:
        provider = self._make_provider(
            _mock_sherpa_module(),
            model="model.onnx",
            tokens="tokens.txt",
            voice_names=("amy",),
        )
        with pytest.raises(ValueError, match="named voices: amy"):
            await provider.synthesize("Hi", voice="nobody")

    @pytest.mark.asyncio
    async def test_streaming_yields_chunks(self) -> None:
        sherpa = _mock_sherpa_module()
        tts_mock = MagicMock()

        def fake_generate(
            text: str,
            sid: int = 0,
            speed: float = 1.0,
            callback: Any = None,
        ) -> None:
            if callback:
                callback([0.1, 0.2], 0.5)
                callback([0.3, 0.4], 1.0)

        tts_mock.generate.side_effect = fake_generate
        sherpa.OfflineTts.return_value = tts_mock

        provider = self._make_provider(
            sherpa,
            model="model.onnx",
            tokens="tokens.txt",
        )

        chunks: list[AudioChunk] = []
        async for chunk in provider.synthesize_stream("Hello"):
            chunks.append(chunk)

        # Should have at least the callback chunks + final marker
        assert len(chunks) >= 2
        assert chunks[-1].is_final is True
        # Non-final chunks should have data
        for c in chunks[:-1]:
            assert len(c.data) > 0

    @pytest.mark.asyncio
    async def test_stream_carries_the_models_sample_rate(self) -> None:
        # Kokoro speaks 24 kHz: chunks labelled with the config's 22.05 kHz
        # default would play slowed down.
        sherpa = _mock_sherpa_module()
        tts_mock = MagicMock(sample_rate=24000)
        tts_mock.generate.side_effect = lambda *_a, callback=None, **_k: callback([0.1], 1.0)
        sherpa.OfflineTts.return_value = tts_mock
        provider = self._make_provider(sherpa, model="model.onnx", tokens="tokens.txt")

        chunks = [chunk async for chunk in provider.synthesize_stream("Bonjour.")]

        assert {chunk.sample_rate for chunk in chunks} == {24000}

    @staticmethod
    def _generate(text: str, sid: int = 0, speed: float = 1.0, callback: Any = None) -> Any:
        """A generate() serving both synthesize() and synthesize_stream()."""
        if callback is not None:
            callback([0.1], 1.0)
        return SimpleNamespace(samples=[0.1], sample_rate=22050)

    @pytest.mark.asyncio
    async def test_a_failed_synthesis_reaches_the_stream_reader(self) -> None:
        # The worker died without its end marker: the reader waited for good.
        sherpa = _mock_sherpa_module()
        tts_mock = MagicMock(sample_rate=22050)
        tts_mock.generate.side_effect = RuntimeError("invalid sid")
        sherpa.OfflineTts.return_value = tts_mock
        provider = self._make_provider(sherpa, model="model.onnx", tokens="tokens.txt")

        async def read_all() -> list[AudioChunk]:
            return [chunk async for chunk in provider.synthesize_stream("Hello.")]

        reader = asyncio.ensure_future(read_all())
        done, _ = await asyncio.wait({reader}, timeout=1.0)
        try:
            assert reader in done
            with pytest.raises(RuntimeError, match="invalid sid"):
                reader.result()
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_closing_the_stream_stops_the_synthesis(self) -> None:
        # A barge-in closes the stream: the synthesis stops at the sentence
        # under way rather than running through the whole text first.
        sherpa = _mock_sherpa_module()
        tts_mock = MagicMock(sample_rate=22050)
        answers: list[int] = []

        def generate(text: str, sid: int = 0, speed: float = 1.0, callback: Any = None) -> None:
            for _ in range(50):
                time.sleep(0.01)
                answers.append(callback([0.1], 0.5))
                if answers[-1] == 0:
                    return

        tts_mock.generate.side_effect = generate
        sherpa.OfflineTts.return_value = tts_mock
        provider = self._make_provider(sherpa, model="model.onnx", tokens="tokens.txt")
        text = " ".join(f"This is sentence {i}, long enough to stand alone." for i in range(3))

        stream = provider.synthesize_stream(text)
        await anext(stream)
        await stream.aclose()

        assert answers[-1] == 0
        assert tts_mock.generate.call_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call", ["synthesize", "synthesize_stream"])
    async def test_the_model_loads_off_the_event_loop(self, call: str) -> None:
        # Read on the loop, a model file (Kokoro: ~126 MB) stalls every session.
        sherpa = _mock_sherpa_module()
        tts_mock = MagicMock(sample_rate=22050)
        tts_mock.generate.side_effect = self._generate
        loaded_on: list[int] = []

        def load(_config: Any) -> MagicMock:
            loaded_on.append(threading.get_ident())
            return tts_mock

        sherpa.OfflineTts.side_effect = load
        provider = self._make_provider(sherpa, model="model.onnx", tokens="tokens.txt")

        if call == "synthesize":
            await provider.synthesize("Hello.")
        else:
            _ = [chunk async for chunk in provider.synthesize_stream("Hello.")]

        assert len(loaded_on) == 1
        assert loaded_on[0] != threading.get_ident()

    @pytest.mark.asyncio
    async def test_concurrent_first_calls_load_the_model_once(self) -> None:
        sherpa = _mock_sherpa_module()
        tts_mock = MagicMock(sample_rate=22050)
        tts_mock.generate.side_effect = self._generate

        def load(_config: Any) -> MagicMock:
            time.sleep(0.05)
            return tts_mock

        sherpa.OfflineTts.side_effect = load
        provider = self._make_provider(sherpa, model="model.onnx", tokens="tokens.txt")

        await asyncio.gather(provider.synthesize("Hello."), provider.synthesize("Hi."))

        assert sherpa.OfflineTts.call_count == 1

    def test_vits_is_the_default_model_type(self) -> None:
        sherpa = _mock_sherpa_module()
        provider = self._make_provider(sherpa, model="piper.onnx", tokens="tokens.txt")

        provider._get_tts()

        sherpa.OfflineTtsKokoroModelConfig.assert_not_called()
        sherpa.OfflineTtsVitsModelConfig.assert_called_once()
        kwargs = sherpa.OfflineTtsModelConfig.call_args.kwargs
        assert kwargs["vits"] is sherpa.OfflineTtsVitsModelConfig.return_value
        assert "kokoro" not in kwargs

    def test_kokoro_model_is_built_with_its_voices_and_language(self) -> None:
        sherpa = _mock_sherpa_module()
        provider = self._make_provider(
            sherpa,
            model_type="kokoro",
            model="model.int8.onnx",
            voices="voices.bin",
            tokens="tokens.txt",
            data_dir="espeak-ng-data",
            lexicon="lexicon-us-en.txt,lexicon-zh.txt",
            lang="fr",
            speaker_id=30,
        )

        provider._get_tts()

        sherpa.OfflineTtsVitsModelConfig.assert_not_called()
        sherpa.OfflineTtsKokoroModelConfig.assert_called_once_with(
            model="model.int8.onnx",
            voices="voices.bin",
            tokens="tokens.txt",
            data_dir="espeak-ng-data",
            lexicon="lexicon-us-en.txt,lexicon-zh.txt",
            lang="fr",
        )
        kwargs = sherpa.OfflineTtsModelConfig.call_args.kwargs
        assert kwargs["kokoro"] is sherpa.OfflineTtsKokoroModelConfig.return_value
        assert "vits" not in kwargs
        assert provider.default_voice == "30"

    def test_kitten_model_is_built_with_its_voices(self) -> None:
        sherpa = _mock_sherpa_module()
        provider = self._make_provider(
            sherpa,
            model_type="kitten",
            model="model.int8.onnx",
            voices="voices.bin",
            tokens="tokens.txt",
            data_dir="espeak-ng-data",
            speaker_id=1,
            voice_names=("expr-voice-2-m", "expr-voice-2-f"),
        )

        provider._get_tts()

        sherpa.OfflineTtsVitsModelConfig.assert_not_called()
        sherpa.OfflineTtsKokoroModelConfig.assert_not_called()
        sherpa.OfflineTtsKittenModelConfig.assert_called_once_with(
            model="model.int8.onnx",
            voices="voices.bin",
            tokens="tokens.txt",
            data_dir="espeak-ng-data",
        )
        kwargs = sherpa.OfflineTtsModelConfig.call_args.kwargs
        assert kwargs["kitten"] is sherpa.OfflineTtsKittenModelConfig.return_value
        assert "vits" not in kwargs
        assert provider.default_voice == "expr-voice-2-f"

    def test_config_refuses_kokoro_without_voices_and_unknown_types(self) -> None:
        from roomkit.voice.tts.sherpa_onnx import SherpaOnnxTTSConfig

        with pytest.raises(ValueError, match=r"voices\.bin"):
            SherpaOnnxTTSConfig(model_type="kokoro", model="model.onnx")
        with pytest.raises(ValueError, match=r"kitten model needs its voices\.bin"):
            SherpaOnnxTTSConfig(model_type="kitten", model="model.onnx")
        with pytest.raises(ValueError, match="Unknown sherpa-onnx TTS model_type"):
            SherpaOnnxTTSConfig(model_type="matcha")

    def test_float32_to_pcm_conversion(self) -> None:
        from roomkit.voice.tts.sherpa_onnx import _float32_to_pcm_s16le

        pcm = _float32_to_pcm_s16le([0.0])
        assert len(pcm) == 2
        assert struct.unpack("<1h", pcm)[0] == 0

        pcm = _float32_to_pcm_s16le([1.0])
        assert struct.unpack("<1h", pcm)[0] == 32767

        pcm = _float32_to_pcm_s16le([-1.0])
        assert struct.unpack("<1h", pcm)[0] == -32767

    def test_wav_header(self) -> None:
        from roomkit.voice.tts.sherpa_onnx import _wrap_wav

        pcm = _make_pcm_s16le([0.5, -0.5])
        wav = _wrap_wav(pcm, sample_rate=16000)

        # WAV starts with RIFF
        assert wav[:4] == b"RIFF"
        assert wav[8:12] == b"WAVE"
        # Data is at the end
        assert wav[-len(pcm) :] == pcm

    def test_import_error(self) -> None:
        fakes = {"sherpa_onnx": None}
        with patch.dict("sys.modules", fakes):
            tts_mod = load_private_copy("roomkit.voice.tts.sherpa_onnx", fakes)

            with pytest.raises(ImportError, match="sherpa-onnx is required"):
                tts_mod.SherpaOnnxTTSProvider(tts_mod.SherpaOnnxTTSConfig())


# ---------------------------------------------------------------------------
# AudioContent data: URL fix
# ---------------------------------------------------------------------------


class TestAudioContentDataURL:
    def test_data_url_accepted(self) -> None:
        from roomkit.models.event import AudioContent

        ac = AudioContent(url="data:audio/wav;base64,AAAA", mime_type="audio/wav")
        assert ac.url.startswith("data:")

    def test_invalid_url_rejected(self) -> None:
        from roomkit.models.event import AudioContent

        with pytest.raises(ValueError, match="URL must start with"):
            AudioContent(url="ftp://example.com/audio.wav", mime_type="audio/wav")

    def test_http_url_still_works(self) -> None:
        from roomkit.models.event import AudioContent

        ac = AudioContent(url="https://example.com/audio.wav", mime_type="audio/wav")
        assert ac.url == "https://example.com/audio.wav"
