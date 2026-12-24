"""Gemini captions through the public RoomKit client and a local Live socket."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator
from typing import Any

import pytest
from roomkit_providers.stt import STTError
from roomkit_providers.stt.gemini import GeminiTranscribeConfig, GeminiTranscribeProvider
from websockets.asyncio.server import ServerConnection, serve

from roomkit.voice.base import AudioChunk, TranscriptionResult


async def _chunks(*payloads: bytes, sample_rate: int = 16000) -> AsyncIterator[AudioChunk]:
    for payload in payloads:
        yield AudioChunk(data=payload, sample_rate=sample_rate)


async def _collect(stream: AsyncIterator[TranscriptionResult]) -> list[TranscriptionResult]:
    return [result async for result in stream]


# --- configuration --------------------------------------------------------


class TestConfig:
    def test_defaults_ask_the_model_to_detect_the_language(self) -> None:
        config = GeminiTranscribeConfig(api_key="k")
        assert config.model == "gemini-3.5-transcribe-live"
        assert config.language_codes == []
        assert config.mode == "VERBATIM"

    def test_mode_is_normalised(self) -> None:
        assert GeminiTranscribeConfig(api_key="k", mode="smart").mode == "SMART"

    def test_an_unknown_mode_is_refused(self) -> None:
        with pytest.raises(ValueError, match="mode must be one of"):
            GeminiTranscribeConfig(api_key="k", mode="creative")

    def test_an_empty_api_key_is_refused(self) -> None:
        with pytest.raises(ValueError, match="api_key"):
            GeminiTranscribeConfig(api_key="  ")

    def test_the_vocabulary_bound_is_enforced(self) -> None:
        with pytest.raises(ValueError, match="1000"):
            GeminiTranscribeConfig(api_key="k", custom_vocabulary=[f"t{i}" for i in range(1001)])


class TestProviderShape:
    def test_it_declares_streaming_and_the_language_override(self) -> None:
        provider = GeminiTranscribeProvider(GeminiTranscribeConfig(api_key="k"))
        assert provider.supports_streaming is True
        assert provider.supports_language_override is True
        assert provider.name == "GeminiTranscribe"


@pytest.mark.parametrize(
    ("hints", "language", "expected"),
    [([], None, None), (["en"], "fr-CA", ["fr-CA"]), (["de", "en"], None, ["de", "en"])],
)
async def test_setup_and_final_words_after_audio_end(
    hints: list[str], language: str | None, expected: list[str] | None
) -> None:
    messages: list[dict[str, Any]] = []

    async def peer(ws: ServerConnection) -> None:
        messages.append(json.loads(await ws.recv())["setup"])
        await ws.send('{"setupComplete":{}}')
        while True:
            message = json.loads(await ws.recv())["realtimeInput"]
            messages.append(message)
            if message.get("audioStreamEnd"):
                break
        await ws.send(b'{"serverContent":{"interimInputTranscription":{"text":"bon"}}}')
        await ws.send(
            '{"serverContent":{"inputTranscription":{"text":"Bonjour."},'
            '"generationComplete":true}}'
        )
        await ws.wait_closed()

    async with serve(peer, "127.0.0.1", 0) as listener, asyncio.timeout(5):
        port = listener.sockets[0].getsockname()[1]
        provider = GeminiTranscribeProvider(
            GeminiTranscribeConfig(
                api_key="fixture",
                base_url=f"ws://127.0.0.1:{port}",
                custom_vocabulary=["RoomKit"],
                language_codes=hints,
                mode="smart",
            )
        )
        try:
            chunks = _chunks(b"ab", b"", b"cd", sample_rate=24000)
            results = await _collect(provider.transcribe_stream(chunks, language=language))
        finally:
            await provider.close()
    setup, audio1, audio2, end = messages
    assert setup["model"] == "models/gemini-3.5-transcribe-live"
    transcription = setup["inputAudioTranscription"]
    assert transcription.get("languageCodes") == expected
    assert transcription["customVocabulary"] == ["RoomKit"]
    assert transcription["mode"] == "SMART"
    assert audio1["audio"]["mimeType"] == "audio/pcm;rate=24000"
    assert [base64.b64decode(m["audio"]["data"]) for m in (audio1, audio2)] == [b"ab", b"cd"]
    assert end == {"audioStreamEnd": True}
    assert [(r.text, r.is_final) for r in results] == [("bon", False), ("Bonjour.", True)]


async def test_final_during_capture_precedes_the_last_chunk() -> None:
    resume = asyncio.Event()

    async def audio() -> AsyncIterator[AudioChunk]:
        yield AudioChunk(b"ab")
        await resume.wait()
        yield AudioChunk(b"cd")

    async def peer(ws: ServerConnection) -> None:
        await ws.recv()
        await ws.send('{"setupComplete":{}}')
        await ws.recv()
        await ws.send(
            '{"serverContent":{"inputTranscription":{"text":"Hello"},"turnComplete":true}}'
        )
        await ws.recv()
        await ws.recv()
        await ws.send(
            '{"serverContent":{"inputTranscription":{"text":"again"},"turnComplete":true}}'
        )
        await ws.wait_closed()

    async with serve(peer, "127.0.0.1", 0) as listener, asyncio.timeout(5):
        port = listener.sockets[0].getsockname()[1]
        provider = GeminiTranscribeProvider(
            GeminiTranscribeConfig(api_key="fixture", base_url=f"ws://127.0.0.1:{port}")
        )
        try:
            replies = provider.transcribe_stream(audio())
            assert (await anext(replies)).text == "Hello"
            resume.set()
            assert [r.text async for r in replies] == ["again"]
        finally:
            await provider.close()


@pytest.mark.parametrize("silence", [True, False])
async def test_one_shot_collects_only_finals_or_ends_after_silence(silence: bool) -> None:
    async def peer(ws: ServerConnection) -> None:
        await ws.recv()
        await ws.send('{"setupComplete":{}}')
        await ws.recv()
        await ws.recv()
        if not silence:
            await ws.send('{"serverContent":{"interimInputTranscription":{"text":"ignored"}}}')
            await ws.send('{"serverContent":{"inputTranscription":{"text":"Hello"}}}')
            await ws.send(
                '{"serverContent":{"inputTranscription":{"text":"again"},"turnComplete":true}}'
            )
        await ws.wait_closed()

    async with serve(peer, "127.0.0.1", 0) as listener, asyncio.timeout(5):
        port = listener.sockets[0].getsockname()[1]
        provider = GeminiTranscribeProvider(
            GeminiTranscribeConfig(api_key="fixture", base_url=f"ws://127.0.0.1:{port}", timeout=1)
        )
        try:
            result = await provider.transcribe(AudioChunk(b"ab"))
        finally:
            await provider.close()
    assert result.text == ("" if silence else "Hello again")
    assert result.is_final


async def test_service_refusal_preserves_status_and_redacts_the_response() -> None:
    async def peer(ws: ServerConnection) -> None:
        await ws.recv()
        await ws.send('{"error":{"code":503,"message":"private"}}')

    async with serve(peer, "127.0.0.1", 0) as listener, asyncio.timeout(5):
        port = listener.sockets[0].getsockname()[1]
        provider = GeminiTranscribeProvider(
            GeminiTranscribeConfig(api_key="fixture", base_url=f"ws://127.0.0.1:{port}")
        )
        try:
            with pytest.raises(STTError) as caught:
                await provider.transcribe(AudioChunk(b"ab"))
        finally:
            await provider.close()
    assert caught.value.status_code == 503
    assert caught.value.retryable
    assert "private" not in str(caught.value)


@pytest.mark.parametrize(
    "chunk",
    [
        AudioChunk(bytes(120200), sample_rate=100),
        AudioChunk(b"x"),
        AudioChunk(b"abcd", channels=2),
    ],
)
async def test_invalid_pcm_or_recording_over_ten_minutes_fails_before_dial(
    chunk: AudioChunk,
) -> None:
    provider = GeminiTranscribeProvider(
        GeminiTranscribeConfig(api_key="fixture", base_url="ws://127.0.0.1:1")
    )
    try:
        with pytest.raises(ValueError, match="at most 10 minutes|mono PCM16"):
            await provider.transcribe(chunk)
    finally:
        await provider.close()
