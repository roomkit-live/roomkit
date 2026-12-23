"""A native Meta stream drives RoomKit turns and speaker attribution over loopback."""

from __future__ import annotations

import asyncio
import contextlib
import json
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from roomkit_providers.stt.meta import MetaSttConfig, MetaSttProvider
from websockets.asyncio.server import ServerConnection, serve

from roomkit import HookExecution, HookResult, HookTrigger, RoomKit, VoiceChannel
from roomkit.models.enums import EventType
from roomkit.voice.audio_frame import AudioFrame
from roomkit.voice.backends.mock import MockVoiceBackend
from roomkit.voice.pipeline import AudioPipelineConfig

_ACK = {"sessionId": "voyager/duplex/TEST"}
_END_OF_STREAM = {"type": "transcript", "transcript": "", "final": True, "audioProcessedMs": 0}

# One turn as the live service sent it in DIARIZATION mode; ENDPOINTING sends
# the same frames without the speaker event, which it would ignore anyway.
_ENDPOINTING_TURN = [
    {"type": "speechStart", "audioProcessedMs": 60, "turnId": 0},
    {"type": "transcript", "transcript": " Bonjour", "final": False, "audioProcessedMs": 1200},
    {"type": "transcript", "transcript": " Bonjour Julie,", "final": False},
    {"type": "speaker", "label": "A", "audioProcessedMs": 4560},
    {"type": "speechEnd", "audioProcessedMs": 4060, "turnId": 0},
    {"type": "speechComplete", "turnId": 0, "transcript": " Bonjour Julie, ça va? "},
    _END_OF_STREAM,
]

Handler = Callable[[ServerConnection], Awaitable[None]]


class _Record:
    """What the scripted server received."""

    def __init__(self) -> None:
        self.handshake: dict[str, Any] = {}
        self.connections = 0


@contextlib.asynccontextmanager
async def _server(handler: Handler) -> AsyncIterator[str]:
    async with serve(handler, "127.0.0.1", 0) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        yield f"ws://127.0.0.1:{port}"


def _provider(url: str, **config: Any) -> MetaSttProvider:
    return MetaSttProvider(
        MetaSttConfig(api_key=secrets.token_hex(16), realtime_url=url, **config)
    )


_PCM_16K = b"\x01\x00" * 1600  # 100 ms of 16 kHz mono


async def _eventually(predicate: Callable[[], bool], timeout: float = 3.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("condition not reached in time")
        await asyncio.sleep(0.02)


class TestVoiceChannelContinuous:
    async def test_diarized_turns_reach_the_room_on_one_stream(self) -> None:
        # Two turns, two voices, one WebSocket: the channel keeps the stream,
        # so "A" and "B" compare, and each turn is its own message.
        record = _Record()
        turn_b = [
            {"type": "speechStart", "audioProcessedMs": 4300, "turnId": 1},
            {"type": "speaker", "label": "B"},
            {"type": "speechEnd", "audioProcessedMs": 9580, "turnId": 1},
            {"type": "speechComplete", "turnId": 1, "transcript": " Oui, je l'ai lu. "},
        ]

        async def handler(ws: ServerConnection) -> None:
            record.connections += 1
            record.handshake = json.loads(await ws.recv())
            await ws.send(json.dumps(_ACK))
            await ws.recv()
            for event in _ENDPOINTING_TURN[:-1]:
                await ws.send(json.dumps(event))
            await ws.recv()
            for event in turn_b:
                await ws.send(json.dumps(event))
            await ws.wait_closed()

        async with _server(handler) as url:
            stt = _provider(url, mode="DIARIZATION")
            backend = MockVoiceBackend()
            channel = VoiceChannel(
                "voice-1", stt=stt, backend=backend, pipeline=AudioPipelineConfig()
            )
            kit = RoomKit(stt=stt, voice=backend)
            kit.register_channel(channel)
            room = await kit.create_room()
            await kit.attach_channel(room.id, "voice-1")
            session = await kit.join(room.id, "voice-1", participant_id="owner")

            async def said() -> list[tuple[Any, str]]:
                events = await kit.store.list_events(room.id, offset=0, limit=20)
                return [
                    (e.metadata.get("sender_name"), e.content.body)
                    for e in events
                    if e.source.channel_id == "voice-1" and e.type == EventType.MESSAGE
                ]

            await backend.simulate_audio_received(session, AudioFrame(data=_PCM_16K * 2))
            for _ in range(150):  # the first turn reached the room: its audio went out
                if await said():
                    break
                await asyncio.sleep(0.02)
            await backend.simulate_audio_received(session, AudioFrame(data=_PCM_16K * 2))

            await _eventually(lambda: record.connections >= 1)
            for _ in range(150):
                messages = await said()
                if len(messages) == 2:
                    break
                await asyncio.sleep(0.02)
            await channel.close()
            await stt.close()

        assert messages == [
            ("Speaker A", "Bonjour Julie, ça va?"),
            ("Speaker B", "Oui, je l'ai lu."),
        ]
        assert record.connections == 1
        assert record.handshake["mode"] == "DIARIZATION"

    async def test_model_endpointing_drives_the_turn(self) -> None:
        # No pipeline VAD: the channel streams everything and the model's
        # speechStart / speechComplete are the turn's only boundaries.
        record = _Record()

        async def handler(ws: ServerConnection) -> None:
            record.connections += 1
            record.handshake = json.loads(await ws.recv())
            await ws.send(json.dumps(_ACK))
            await ws.recv()
            for event in _ENDPOINTING_TURN[:-1]:
                await ws.send(json.dumps(event))
            await ws.wait_closed()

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
            await stt.close()

        assert transcripts == ["Bonjour Julie, ça va?"]
        assert speech_starts
        assert record.handshake["mode"] == "ENDPOINTING"
        assert record.handshake["audioEncoding"] == "PCM_16KHZ"
