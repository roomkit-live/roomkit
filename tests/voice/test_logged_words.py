"""What a person says, and what the agent says, reaches no log record above
DEBUG on a voice channel's main paths: the final transcript, an echo of the
agent's own voice, a barge-in. Each record there carries the words' length;
the words go to DEBUG through ``redact()``, and only with content logging on
(RMK-2589; ``roomkit.telemetry.redaction``)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any

import pytest

from roomkit import HookExecution, HookResult, HookTrigger, RoomKit, VoiceChannel
from roomkit.channels.voice import TTSPlaybackState
from roomkit.voice.audio_frame import AudioFrame
from roomkit.voice.backends.mock import MockVoiceBackend
from roomkit.voice.base import AudioChunk, TranscriptionResult, VoiceCapability
from roomkit.voice.interruption import InterruptionConfig, InterruptionStrategy
from roomkit.voice.pipeline import AudioPipelineConfig
from roomkit.voice.pipeline.backchannel.base import BackchannelDecision
from roomkit.voice.pipeline.backchannel.mock import MockBackchannelDetector
from roomkit.voice.pipeline.vad.base import VADEvent, VADEventType
from roomkit.voice.pipeline.vad.mock import MockVADProvider
from roomkit.voice.stt.base import STTProvider

_SILENT_CHUNK = AudioFrame(data=b"\x00\x00" * 1600)
_SPEECH = AudioFrame(data=(1000).to_bytes(2, "little", signed=True) * 320)  # 20 ms
_WORDS = "Zanzibar"  # in every transcript: no record above DEBUG may hold it


class _ScriptSTT(STTProvider):
    """Server-endpointing STT that says its scripted results on the first
    cycle; ``closed`` once the channel let its stream go."""

    def __init__(self, results: list[TranscriptionResult]) -> None:
        self._results = list(results)
        self.closed = asyncio.Event()

    @property
    def supports_streaming(self) -> bool:
        return True

    async def transcribe(self, audio: Any, *, language: str | None = None) -> TranscriptionResult:
        return TranscriptionResult(text="", is_final=True)

    async def transcribe_stream(
        self, audio_stream: AsyncIterator[AudioChunk], *, language: str | None = None
    ) -> AsyncIterator[TranscriptionResult]:
        try:
            async for _ in audio_stream:
                break
            while self._results:
                yield self._results.pop(0)
        finally:
            self.closed.set()


_PATHS = {
    # The person's final, nothing playing: it reaches the room.
    "final transcript": ([TranscriptionResult(text=f"Hello {_WORDS}", is_final=True)], None),
    # A final heard while the agent speaks, which nothing cut: the agent's echo.
    "echo": (
        [TranscriptionResult(text=f"il fera beau à {_WORDS}", is_final=True)],
        f"Demain à {_WORDS}, il fera beau.",
    ),
    # A partial the strategy lets cut the playback, then its final.
    "barge-in": (
        [
            TranscriptionResult(text=f"Attends, {_WORDS}", is_final=False),
            TranscriptionResult(text=f"Attends, et pour {_WORDS} ?", is_final=True),
        ],
        "Demain à Québec, il fera beau.",
    ),
}


@pytest.mark.parametrize("path", list(_PATHS))
async def test_a_voice_channel_logs_no_words_above_debug(
    path: str, caplog: pytest.LogCaptureFixture
) -> None:
    results, playing = _PATHS[path]
    detector = MockBackchannelDetector(decisions=[BackchannelDecision(is_backchannel=False)])
    stt = _ScriptSTT(results)
    backend = MockVoiceBackend(capabilities=VoiceCapability.INTERRUPTION)
    channel = VoiceChannel(
        "voice-1",
        stt=stt,
        backend=backend,
        pipeline=AudioPipelineConfig(),  # no VAD + streaming STT = continuous
        interruption=InterruptionConfig(
            strategy=InterruptionStrategy.SEMANTIC, backchannel_detector=detector
        ),
    )
    kit = RoomKit(stt=stt, voice=backend)
    kit.register_channel(channel)
    await kit.create_room(room_id="r1")
    await kit.attach_channel("r1", "voice-1")
    session = await kit.connect_voice("r1", "user-1", "voice-1")
    heard = asyncio.Event()

    @kit.hook(HookTrigger.ON_TRANSCRIPTION)
    async def on_transcription(event: Any, context: object) -> HookResult:
        heard.set()
        return HookResult.allow()

    if playing is not None:
        channel._playing_sessions[session.id] = TTSPlaybackState(  # noqa: SLF001
            session_id=session.id, text=playing
        )
    with caplog.at_level(logging.DEBUG, logger="roomkit"):
        await backend.simulate_audio_received(session, _SILENT_CHUNK)
        async with asyncio.timeout(5):
            await stt.closed.wait()
            if path != "echo":  # an echo reaches no hook
                await heard.wait()
        await channel.close()
        await kit.close()

    above_debug = [r.getMessage() for r in caplog.records if r.levelno > logging.DEBUG]
    assert [m for m in above_debug if _WORDS in m] == []
    # The path ran and said so, its words' length in place of the words.
    assert [m for m in above_debug if m.endswith(" chars)")]


class _WordsOnCue(STTProvider):
    """Streaming STT that says its partial once ``cue`` is set, and keeps
    its stream open until the channel lets it go."""

    def __init__(self, text: str) -> None:
        self._text = text
        self.cue = asyncio.Event()

    @property
    def supports_streaming(self) -> bool:
        return True

    async def transcribe(self, audio: Any, *, language: str | None = None) -> TranscriptionResult:
        return TranscriptionResult(text="", is_final=True)

    async def transcribe_stream(
        self, audio_stream: AsyncIterator[AudioChunk], *, language: str | None = None
    ) -> AsyncIterator[TranscriptionResult]:
        await self.cue.wait()
        yield TranscriptionResult(text=self._text, is_final=False)
        async for _ in audio_stream:
            pass


async def test_the_words_of_a_turn_over_a_reply_reach_no_record_above_debug(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A VAD segment under way when a reply starts is the person's turn over
    it, and its words cut the reply (RMK-2583): they are logged as the
    other barge-ins' are."""
    stt = _WordsOnCue(f"Attends, {_WORDS}")
    backend = MockVoiceBackend(capabilities=VoiceCapability.INTERRUPTION)
    channel = VoiceChannel(
        "voice-1",
        stt=stt,
        backend=backend,
        pipeline=AudioPipelineConfig(vad=MockVADProvider()),
        interruption=InterruptionConfig(
            strategy=InterruptionStrategy.SEMANTIC,
            backchannel_detector=MockBackchannelDetector(
                decisions=[BackchannelDecision(is_backchannel=False)]
            ),
        ),
    )
    kit = RoomKit(stt=stt, voice=backend)
    kit.register_channel(channel)
    await kit.create_room(room_id="r1")
    await kit.attach_channel("r1", "voice-1")
    session = await kit.connect_voice("r1", "user-1", "voice-1")
    cut = asyncio.Event()

    @kit.hook(HookTrigger.ON_BARGE_IN, HookExecution.ASYNC)
    async def on_barge_in(event: object, context: object) -> None:
        cut.set()

    with caplog.at_level(logging.DEBUG, logger="roomkit"):
        channel._on_pipeline_vad_event(session, VADEvent(type=VADEventType.SPEECH_START))  # noqa: SLF001
        channel._on_pipeline_speech_frame(session, _SPEECH)  # noqa: SLF001
        channel._playing_sessions[session.id] = TTSPlaybackState(  # noqa: SLF001
            session_id=session.id, text="Demain à Québec, il fera beau."
        )  # the reply starts, the speech goes on
        channel._on_pipeline_speech_frame(session, _SPEECH)  # noqa: SLF001
        stt.cue.set()
        async with asyncio.timeout(5):
            await cut.wait()
        await channel.close()
        await kit.close()

    above_debug = [r.getMessage() for r in caplog.records if r.levelno > logging.DEBUG]
    assert [m for m in above_debug if _WORDS in m] == []
    assert any(m.startswith("Barge-in on the turn's words") for m in above_debug), above_debug
