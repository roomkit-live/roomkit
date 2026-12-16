"""Sentence adaptation, cancellation and inline clips (RFC §12.2)."""

from __future__ import annotations

import base64
from collections.abc import AsyncGenerator, AsyncIterator

import pytest

from roomkit import VoiceChannel
from roomkit.models.event import AudioContent
from roomkit.voice import AudioChunk, TTSContext, TTSContextLevel
from roomkit.voice.tts import MockTTSProvider, StreamingTTSAdapter, TTSMode, TTSProvider
from roomkit.voice.tts.audio_utils import wrap_wav


class Engine(MockTTSProvider):
    def __init__(self, *chunks: AudioChunk) -> None:
        super().__init__(context_level=TTSContextLevel.TEXT)
        self.chunks = chunks
        self.finished: list[str] = []

    @property
    def supports_sentence_synthesis(self) -> bool:
        return True

    async def synthesize_stream(
        self, text: str, *, voice: str | None = None, context: TTSContext | None = None
    ) -> AsyncIterator[AudioChunk]:
        self.calls.append({"text": text, "voice": voice})
        self.contexts.append(context)
        try:
            for chunk in self.chunks:
                yield chunk
        finally:
            self.finished.append(text)


async def sentences() -> AsyncGenerator[str]:
    yield "  One. "
    yield "  "
    yield "Two."


async def test_immediate_pcm_one_marker_and_one_turn() -> None:
    engine = Engine(AudioChunk(b"ab", 24000, is_final=True), AudioChunk(b"", is_final=True))
    adapter = StreamingTTSAdapter(engine)
    snapshot = TTSContext("session", (), "next")
    stream = adapter.synthesize_stream_input(sentences(), voice="fr", context=snapshot)
    assert await anext(stream) == AudioChunk(b"ab", 24000)
    assert engine.calls == [{"text": "One.", "voice": "fr"}]
    assert [part async for part in stream] == [
        AudioChunk(b"ab", 24000),
        AudioChunk(b"", 24000, is_final=True),
    ]
    assert engine.finished == ["One.", "Two."]
    assert engine.contexts == [snapshot, snapshot]
    assert adapter.context_level == TTSContextLevel.TEXT
    adapter.release_context("session")
    assert engine.released == ["session"]


async def test_cut_closes_both_streams_without_reading_ahead() -> None:
    closed = []

    async def source() -> AsyncGenerator[str]:
        try:
            yield "One."
            pytest.fail("advanced the text while audio was still playing")
        finally:
            closed.append(True)

    engine = Engine(AudioChunk(b"ab"), AudioChunk(b"cd"))
    stream = StreamingTTSAdapter(engine).synthesize_stream_input(source())
    assert (await anext(stream)).data == b"ab"
    await stream.aclose()
    assert closed and engine.finished == ["One."]


@pytest.mark.parametrize(
    "bad",
    [
        AudioChunk(b"ab", 24000),
        AudioChunk(b"ab", channels=2),
        AudioChunk(b"ab", format="mp3"),
        AudioChunk(b"x"),
        AudioChunk(b"ab", sample_rate=0),
        AudioChunk(b"ab", channels=0),
    ],
)
async def test_invalid_audio_stops_without_retry(bad: AudioChunk) -> None:
    engine = Engine(AudioChunk(b"ab"), bad)
    with pytest.raises(ValueError):
        async for _ in StreamingTTSAdapter(engine).synthesize_stream_input(sentences()):
            pass
    assert engine.finished == ["One."]


def test_mode_local_to_channel_and_requires_backend() -> None:
    engine = Engine()
    assert not VoiceChannel("silent", tts=engine).supports_streaming_delivery
    assert not engine.supports_streaming_input
    adapter = StreamingTTSAdapter(engine)
    assert VoiceChannel("native", tts=adapter, tts_mode=TTSMode.NATIVE)._tts is adapter
    with pytest.raises(ValueError, match="adapted"):
        StreamingTTSAdapter(adapter)
    with pytest.raises(ValueError, match="TTSMode"):
        VoiceChannel("invalid", tts=engine, tts_mode="unknown")


class Clip(TTSProvider):
    def __init__(self, url: str) -> None:
        self.url = url

    @property
    def supports_sentence_synthesis(self) -> bool:
        return True

    async def synthesize(self, text: str, *, voice: str | None = None) -> AudioContent:
        return AudioContent(url=self.url, mime_type="audio/wav")


def inline(wav: bytes) -> str:
    return "data:audio/wav;base64," + base64.b64encode(wav).decode()


@pytest.mark.parametrize(
    "url",
    [
        "https://example.invalid/clip.wav",
        "data:audio/mpeg;base64,AQID",
        "data:audio/wav;base64,!?",
        inline(b"bad"),
        inline(wrap_wav(b"abcd", 16000, 2)),
        inline(wrap_wav(b"x", 16000)),
        inline(wrap_wav(b"ab", 16000)[:-1]),
        inline(wrap_wav(b"", 16000)),
    ],
)
async def test_clip_refuses_invalid_audio_or_remote_url(url: str) -> None:
    with pytest.raises(ValueError):
        await anext(Clip(url).synthesize_stream("one"))
