"""Tests for VoxtralSTTProvider (Mistral Voxtral Transcribe 3).

The streaming tests run the provider against a real WebSocket server on
localhost, scripted with the frames the live service sent on 2026-10-21, so
the close codes and the frame types go through the actual protocol stack.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import pytest
from roomkit_providers.stt.voxtral import (
    VoxtralSTTConfig,
    VoxtralSTTProvider,
    VoxtralTurnDetection,
)
from websockets.asyncio.server import ServerConnection, serve

from roomkit import HookExecution, HookResult, HookTrigger, RoomKit, VoiceChannel
from roomkit.voice.audio_frame import AudioFrame
from roomkit.voice.backends.mock import MockVoiceBackend
from roomkit.voice.base import AudioChunk, TranscriptionResult
from roomkit.voice.pipeline import AudioPipelineConfig

_CREATED = {
    "type": "session.created",
    "session": {
        "request_id": "ws-test",
        "model": "voxtral-mini-transcribe-realtime-3-0-4",
        "audio_format": {"encoding": "pcm_s16le", "sample_rate": 16000},
        "target_streaming_delay_ms": None,
        "turn_detection": None,
    },
}


def _delta(text: str) -> dict[str, Any]:
    return {"type": "transcription.text.delta", "text": text}


def _done(text: str) -> dict[str, Any]:
    return {
        "type": "transcription.done",
        "model": "voxtral-mini-transcribe-realtime-3-0-4",
        "text": text,
        "language": None,
        "segments": [],
        "usage": {"prompt_audio_seconds": 7},
    }


_START = {"type": "turn.start", "time_s": 0.0}
_EAGER = {"type": "turn.eager_end", "time_s": 4.88}
_RESUME = {"type": "turn.resume", "time_s": 5.2}
_END = {"type": "turn.end", "time_s": 5.84, "end_reason": "threshold"}

# One turn as the live service sent it (2026-10-21), eager end and resume included.
_TURN = [
    _START,
    _delta("Hi"),
    _delta(","),
    _delta(" I"),
    _delta(" would"),
    _delta(" like"),
    _delta(" a"),
    _delta(" table"),
    _EAGER,
    _RESUME,
    _delta("."),
    _END,
]


def _replayed(capture: list[tuple[float, dict[str, Any]]], scale: float) -> list[Any]:
    """A capture's events, ``(seconds, event)`` as received, with its pauses scaled."""
    script: list[Any] = []
    previous = capture[0][0]
    for at, event in capture:
        script += [(at - previous) * scale, event]
        previous = at
    return script


# The live session's events after its first audio (2026-10-21, aggressive
# preset, 480 ms delay), eager ends left out.
_ITALY = _replayed(
    [
        (0.798, _START),
        (1.086, _delta("What")),
        (1.191, _delta(" is")),
        (1.283, _delta(" the")),
        (1.856, _delta(" capital")),
        (1.947, {"type": "turn.end", "time_s": 1.2, "end_reason": "threshold"}),
        (1.947, _delta(" of")),
        (2.272, {"type": "turn.start", "time_s": 1.44}),
        (2.272, _delta(" Italy")),
        (2.363, _delta("?")),
        (3.266, _delta(" Answer")),
        (3.363, _delta(" in")),
        (3.611, _delta(" one")),
        (4.022, _delta(" word")),
        (4.088, _delta(".")),
        (4.526, {"type": "turn.end", "time_s": 3.68, "end_reason": "threshold"}),
        (6.583, _done("What is the capital of Italy? Answer in one word.")),
    ],
    scale=0.2,
)

Handler = Callable[[ServerConnection], Awaitable[None]]
Script = list[dict[str, Any] | float]
"""Events to send, a float being a pause in seconds."""


class _Record:
    """What the scripted server received."""

    def __init__(self) -> None:
        self.update: dict[str, Any] = {}
        self.appends: list[str] = []
        self.controls: list[dict[str, Any]] = []
        self.path = ""
        self.authorization: str | None = None
        self.connections = 0

    @property
    def audio(self) -> bytes:
        return b"".join(base64.b64decode(piece) for piece in self.appends)


async def _play(ws: ServerConnection, script: Script) -> None:
    for item in script:
        if isinstance(item, float):
            await asyncio.sleep(item)
        else:
            await ws.send(json.dumps(item))


def _scripted(
    record: _Record,
    *,
    on_audio: Script = (),  # type: ignore[assignment]
    on_end: Script = (),  # type: ignore[assignment]
    updated: dict[str, Any] | None = None,
) -> Handler:
    """Open the session, take its settings, then play ``on_audio`` after the first
    append and ``on_end`` once the audio ends, then drop the line as the service
    does after ``transcription.done``."""

    async def handler(ws: ServerConnection) -> None:
        record.connections += 1
        record.path = ws.request.path if ws.request else ""
        record.authorization = ws.request.headers.get("Authorization") if ws.request else None
        await ws.send(json.dumps(_CREATED))
        record.update = json.loads(await ws.recv())
        await ws.send(json.dumps(updated or {"type": "session.updated", "session": {}}))
        played = False
        async for message in ws:
            event = json.loads(message)
            if event["type"] == "input_audio.append":
                record.appends.append(event["audio"])
                if not played:
                    played = True
                    await _play(ws, list(on_audio))
                continue
            record.controls.append(event)
            if event["type"] == "input_audio.end":
                break
        await _play(ws, list(on_end))
        ws.transport.abort()

    return handler


@contextlib.asynccontextmanager
async def _server(handler: Handler, **kwargs: Any) -> AsyncIterator[str]:
    async with serve(handler, "127.0.0.1", 0, **kwargs) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        yield f"ws://127.0.0.1:{port}"


def _provider(url: str, **config: Any) -> VoxtralSTTProvider:
    config.setdefault("final_wait_ms", 50)
    config.setdefault("realtime_model", "voxtral-mini-transcribe-realtime-3")
    return VoxtralSTTProvider(VoxtralSTTConfig(api_key="test-key", realtime_url=url, **config))


async def _chunks(*chunks: AudioChunk) -> AsyncIterator[AudioChunk]:
    for chunk in chunks:
        yield chunk


async def _drain(stream: AsyncIterator[TranscriptionResult]) -> list[TranscriptionResult]:
    """Every result of a stream, failing rather than hanging if it never ends."""

    async def read() -> list[TranscriptionResult]:
        return [result async for result in stream]

    return await asyncio.wait_for(read(), timeout=5)


async def _collect(
    provider: VoxtralSTTProvider, *chunks: AudioChunk, language: str | None = None
) -> list[TranscriptionResult]:
    return await _drain(provider.transcribe_stream(_chunks(*chunks), language=language))


def _finals(results: list[TranscriptionResult]) -> list[str]:
    return [r.text for r in results if r.is_final]


_PCM_16K = b"\x01\x00" * 1600  # 100 ms of 16 kHz mono
_SPEECH_START = TranscriptionResult(text="", is_final=False, is_speech_start=True)


class TestStreaming:
    async def test_session_takes_every_setting_before_the_audio(self) -> None:
        record = _Record()
        async with _server(_scripted(record, on_end=[_done("")])) as url:
            provider = _provider(
                url,
                context_bias=["Northwind", "Alder Creek Design"],
                turn_detection=VoxtralTurnDetection.aggressive(),
                streaming_delay_ms=240,
            )
            await _collect(
                provider, AudioChunk(data=_PCM_16K, sample_rate=16000), language="fr-FR"
            )

        assert record.path == "/?model=voxtral-mini-transcribe-realtime-3"
        assert record.authorization == "Bearer test-key"
        assert record.update == {
            "type": "session.update",
            "session": {
                "audio_format": {"encoding": "pcm_s16le", "sample_rate": 16000},
                "target_streaming_delay_ms": 240,
                "language": "fr",
                "context_bias": ["Northwind", "Alder Creek Design"],
                "turn_detection": {
                    "start_threshold": 0.5,
                    "eager_end_threshold": 0.4,
                    "end_threshold": 0.33,
                    "min_silence_ms": 300,
                    "end_timeout_ms": 2500,
                },
            },
        }
        assert record.audio == _PCM_16K
        assert record.controls == [{"type": "input_audio.end"}]

    async def test_without_turn_detection_none_is_sent(self) -> None:
        record = _Record()
        async with _server(_scripted(record, on_end=[_done("")])) as url:
            await _collect(
                _provider(url, turn_detection=None), AudioChunk(data=_PCM_16K, sample_rate=16000)
            )

        assert "turn_detection" not in record.update["session"]
        assert "language" not in record.update["session"]

    async def test_a_turn_is_final_once_its_last_words_had_time(self) -> None:
        # The text of the turn's end followed turn.end by 0.29 s live: within
        # the wait, it belongs to the turn.
        record = _Record()
        script: Script = [*_TURN, 0.02, _delta(" please"), 0.3]
        async with _server(_scripted(record, on_audio=script, on_end=[_done("")])) as url:
            stream = _provider(url, final_wait_ms=150).transcribe_stream(
                _chunks(AudioChunk(data=_PCM_16K, sample_rate=16000))
            )
            results = await _drain(stream)

        assert results[0] == _SPEECH_START
        assert _finals(results) == ["Hi, I would like a table. please"]

    async def test_two_turns_as_the_live_service_cut_them(self) -> None:
        # Mistral's aggressive preset at a 480 ms delay, live on 2026-10-21, a
        # fifth of the time: the first turn ended after "capital", and " of",
        # " Italy" and "?" came after its end and after the next turn.start.
        record = _Record()
        async with _server(_scripted(record, on_audio=_ITALY, on_end=[0.4])) as url:
            results = await _collect(
                _provider(url, streaming_delay_ms=96, final_wait_ms=116),
                AudioChunk(data=_PCM_16K, sample_rate=16000),
            )

        assert _finals(results) == ["What is the capital of Italy?", "Answer in one word."]
        assert [r for r in results if r.is_speech_start] == [_SPEECH_START, _SPEECH_START]

    async def test_the_next_turns_own_words_are_never_the_last_ones(self) -> None:
        # Live with the defaults: the next turn started 0.05 s after turn.end,
        # and its first word came within the final wait. That word trails its
        # turn.start by a streaming delay; the ending turn's tail does not.
        record = _Record()
        script: Script = [
            *_TURN,
            0.02,
            _START,
            _delta(" please"),  # the ending turn's tail, at once
            0.15,
            _delta(" For"),  # the next turn's own word, a delay after its start
            _delta(" two."),
            _END,
            0.3,
        ]
        async with _server(_scripted(record, on_audio=script, on_end=[_done("")])) as url:
            results = await _collect(
                _provider(url, streaming_delay_ms=80, final_wait_ms=500),
                AudioChunk(data=_PCM_16K, sample_rate=16000),
            )

        assert _finals(results) == ["Hi, I would like a table. please", "For two."]

    async def test_per_utterance_final_is_the_done_text(self) -> None:
        record = _Record()
        on_end: Script = [_delta("Thanks"), _delta("."), _done("Thanks.")]
        async with _server(_scripted(record, on_end=on_end)) as url:
            results = await _collect(
                _provider(url, turn_detection=None),
                AudioChunk(data=_PCM_16K, sample_rate=16000),
                AudioChunk(data=_PCM_16K, sample_rate=16000, is_final=True),
            )

        assert record.audio == _PCM_16K * 2
        assert results == [
            TranscriptionResult(text="Thanks", is_final=False),
            TranscriptionResult(text="Thanks.", is_final=False),
            TranscriptionResult(text="Thanks."),
        ]

    async def test_a_backlog_leaves_in_appends_of_100_ms(self) -> None:
        record = _Record()
        async with _server(_scripted(record, on_end=[_done("")])) as url:
            await _collect(_provider(url), AudioChunk(data=_PCM_16K * 5, sample_rate=16000))

        assert [len(base64.b64decode(piece)) for piece in record.appends] == [3200] * 5

    async def test_documented_rates_go_through_untouched(self) -> None:
        record = _Record()
        pcm = b"\x02\x00" * 2400
        async with _server(_scripted(record, on_end=[_done("")])) as url:
            await _collect(_provider(url), AudioChunk(data=pcm, sample_rate=24000))

        assert record.update["session"]["audio_format"]["sample_rate"] == 24000
        assert record.audio == pcm

    async def test_other_rates_are_resampled_to_16khz(self) -> None:
        record = _Record()
        async with _server(_scripted(record, on_end=[_done("")])) as url:
            await _collect(_provider(url), AudioChunk(data=b"\x03\x00" * 1200, sample_rate=12000))

        assert record.update["session"]["audio_format"]["sample_rate"] == 16000
        assert len(record.audio) == 1600 * 2  # 100 ms at 16 kHz

    async def test_no_audio_opens_no_connection(self) -> None:
        record = _Record()
        async with _server(_scripted(record)) as url:
            results = await _collect(
                _provider(url), AudioChunk(data=b"", sample_rate=16000, is_final=True)
            )

        assert results == []
        assert record.connections == 0

    async def test_failing_audio_source_still_ends_the_audio(self) -> None:
        record = _Record()

        async def broken() -> AsyncIterator[AudioChunk]:
            yield AudioChunk(data=_PCM_16K, sample_rate=16000)
            raise RuntimeError("microphone unplugged")

        async with _server(_scripted(record, on_end=[_done("Hello.")])) as url:
            provider = _provider(url, turn_detection=None)
            results = []
            with pytest.raises(RuntimeError, match="microphone unplugged"):
                async for result in provider.transcribe_stream(broken()):
                    results.append(result)

        assert record.controls == [{"type": "input_audio.end"}]
        assert _finals(results) == ["Hello."]


# ---------------------------------------------------------------------------
# RoomKit channel integration
# ---------------------------------------------------------------------------


async def _eventually(predicate: Callable[[], bool], timeout: float = 3.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("condition not reached in time")
        await asyncio.sleep(0.02)


class TestVoiceChannelContinuous:
    async def test_model_turn_detection_drives_the_turn(self) -> None:
        # No pipeline VAD: the channel streams everything, and the model's
        # turn.start / turn.end are the turn's only boundaries.
        record = _Record()
        handler = _scripted(record, on_audio=list(_TURN), on_end=[_done("")])

        transcripts: list[str] = []
        speech_starts: list[Any] = []
        async with _server(handler) as url:
            stt = _provider(url)
            backend = MockVoiceBackend()
            channel = VoiceChannel(
                "voice-1", stt=stt, backend=backend, pipeline=AudioPipelineConfig()
            )
            kit = RoomKit(stt=stt, voice=backend)
            kit.register_channel(channel)

            @kit.hook(HookTrigger.ON_TRANSCRIPTION)
            async def on_transcription(event: Any, ctx: Any) -> HookResult:
                transcripts.append(event.text)
                return HookResult.allow()

            @kit.hook(HookTrigger.ON_SPEECH_START, execution=HookExecution.ASYNC)
            async def on_speech_start(event: Any, ctx: Any) -> None:
                speech_starts.append(event)

            room = await kit.create_room()
            await kit.attach_channel(room.id, "voice-1")
            session = await kit.join(room.id, "voice-1", participant_id="user-1")
            assert channel._continuous_stt

            await backend.simulate_audio_received(session, AudioFrame(data=_PCM_16K * 2))
            await _eventually(lambda: bool(transcripts))
            await channel.close()

        assert transcripts == ["Hi, I would like a table."]
        assert speech_starts
        assert record.update["session"]["turn_detection"]["min_silence_ms"] == 500

    @pytest.mark.wallclock  # a live capture replayed in real time
    async def test_a_turn_started_during_the_wait_stays_whole(self) -> None:
        # The live capture: the next turn starts before the first one's last
        # words. The server plays its events while the audio comes and stops
        # at input_audio.end, as the service does; a second session would hear
        # only what was said after the first one ended. The channel keeps the
        # session, so neither turn is cut.
        record = _Record()
        rest_of_turn_2: Script = [_START, _delta(" in one word."), _END]

        async def live(ws: ServerConnection) -> None:
            record.connections += 1
            script = _ITALY[:-2] if record.connections == 1 else rest_of_turn_2
            await ws.send(json.dumps(_CREATED))
            await ws.recv()
            await ws.send(json.dumps({"type": "session.updated", "session": {}}))
            player: asyncio.Task[None] | None = None
            async for message in ws:
                kind = json.loads(message)["type"]
                if kind == "input_audio.append" and player is None:
                    player = asyncio.create_task(_play(ws, list(script)))
                elif kind == "input_audio.end":
                    break
            if player is not None:
                player.cancel()
            await ws.send(json.dumps(_done("")))
            ws.transport.abort()

        transcripts: list[str] = []
        async with _server(live) as url:
            stt = _provider(url, streaming_delay_ms=96, final_wait_ms=116)
            backend = MockVoiceBackend()
            channel = VoiceChannel(
                "voice-1", stt=stt, backend=backend, pipeline=AudioPipelineConfig()
            )
            kit = RoomKit(stt=stt, voice=backend)
            kit.register_channel(channel)

            @kit.hook(HookTrigger.ON_TRANSCRIPTION)
            async def on_transcription(event: Any, ctx: Any) -> HookResult:
                transcripts.append(event.text)
                return HookResult.allow()

            room = await kit.create_room()
            await kit.attach_channel(room.id, "voice-1")
            session = await kit.join(room.id, "voice-1", participant_id="user-1")

            async def microphone() -> None:
                while True:
                    await backend.simulate_audio_received(session, AudioFrame(data=_PCM_16K))
                    await asyncio.sleep(0.1)

            mic = asyncio.create_task(microphone())
            with contextlib.suppress(AssertionError):
                await _eventually(lambda: len(transcripts) >= 2, timeout=3.0)
            mic.cancel()
            await channel.close()

        assert transcripts == ["What is the capital of Italy?", "Answer in one word."]
        assert record.connections == 1
