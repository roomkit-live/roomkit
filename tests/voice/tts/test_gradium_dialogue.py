"""Full-Duplex TTS on a local peer, with the production WebSocket handshake."""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import random
import wave
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from websockets.asyncio import client
from websockets.asyncio.server import ServerConnection, serve

from roomkit import DialogueTurn
from roomkit.voice.tts import GradiumTTSConfig, GradiumTTSProvider

VOICES = {"Zoe": "z", "Ada": "a"}
LINES = [
    DialogueTurn(speaker="Zoe", text="Listen.", style="whispering"),
    DialogueTurn(speaker="Zoe", text="Again."),
    DialogueTurn(speaker="Ada", text="Okay."),
]


async def lines() -> AsyncIterator[DialogueTurn]:
    for line in LINES:
        yield line


async def read(ws: ServerConnection) -> Any:
    return json.loads(await ws.recv())


async def send(ws: ServerConnection, kind: str, **data: Any) -> None:
    await ws.send(json.dumps({"type": kind, **data}))


@asynccontextmanager
async def peer(
    monkeypatch: pytest.MonkeyPatch,
    script: Callable[[ServerConnection], Awaitable[None]],
    **config: Any,
) -> AsyncIterator[GradiumTTSProvider]:
    done = asyncio.get_running_loop().create_future()

    async def run(ws: ServerConnection) -> None:
        try:
            assert ws.request is not None and ws.request.headers["x-api-key"] == "fixture"
            await script(ws)
        except Exception as error:
            done.set_exception(error)
        else:
            done.set_result(None)

    connect = client.connect
    async with serve(run, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]

        def local(url: str, **kwargs: Any) -> Any:
            assert url == "wss://us.api.gradium.ai/api/speech/tts"
            return connect(f"ws://127.0.0.1:{port}", **kwargs)

        monkeypatch.setattr(client, "connect", local)
        async with asyncio.timeout(5):
            yield GradiumTTSProvider(GradiumTTSConfig(api_key="fixture", **config))
            await done


async def test_clip_in_first_appearance_order_with_reset_and_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def script(ws: ServerConnection) -> None:
        assert await read(ws) == {
            "type": "setup",
            "model_name": "full-duplex-tts",
            "voice_id": "z",
            "additional_voice_ids": ["a"],
            "output_format": "pcm_16000",
            "json_config": {
                "turn_gap": 4,
                "padding_bonus": -0.75,
                "separate_output_streams": False,
            },
        }
        await send(ws, "ready", sample_rate=16000)
        for speaker, text in [(0, "[whispering] Listen."), (0, "[none] Again."), (1, "Okay.")]:
            assert await read(ws) == {"type": "text", "speaker_id": speaker, "text": text}
        assert await read(ws) == {"type": "end_of_stream"}
        await send(ws, "audio", audio="AQIDBA==")
        await send(ws, "end_of_stream")

    async with peer(monkeypatch, script, turn_gap=4, padding_bonus=-0.75) as provider:
        assert provider.max_dialogue_speakers == 3 and provider.supports_dialogue_streaming
        clip = await provider.synthesize_dialogue(LINES, {**VOICES, "Unused": "unused"})
        assert clip.transcript == "Zoe: Listen.\nZoe: Again.\nAda: Okay."
        assert clip.mime_type == "audio/wav" and clip.duration_seconds == 2 / 16000
        with wave.open(io.BytesIO(base64.b64decode(clip.url.split(",")[1]))) as wav:
            assert wav.getframerate() == 16000
            assert wav.readframes(2) == bytes([1, 2, 3, 4])


async def test_audio_before_last_line_then_drain(monkeypatch: pytest.MonkeyPatch) -> None:
    resume = asyncio.Event()

    async def turns() -> AsyncIterator[DialogueTurn]:
        yield LINES[0]
        await resume.wait()
        yield LINES[2]

    async def script(ws: ServerConnection) -> None:
        assert (await read(ws))["voice_id"] == "a"
        await send(ws, "ready")
        assert (await read(ws))["speaker_id"] == 1
        await send(ws, "audio", audio="AQI=", start_s=0.08)
        assert (await read(ws))["speaker_id"] == 0
        assert (await read(ws))["type"] == "end_of_stream"
        await send(ws, "audio", audio="AwQ=")
        await send(ws, "end_of_stream")

    async with peer(monkeypatch, script) as provider:
        stream = provider.synthesize_dialogue_stream_input(turns(), VOICES)
        first = await anext(stream)
        assert first.timestamp_ms == 80 and first.data == bytes([1, 2])
        resume.set()
        rest = [(c.data, c.is_final) async for c in stream]
        assert rest == [(bytes([3, 4]), False), (b"", True)]


async def test_three_tracks_and_listener_reaction(monkeypatch: pytest.MonkeyPatch) -> None:
    async def script(ws: ServerConnection) -> None:
        setup = await read(ws)
        assert setup["json_config"]["separate_output_streams"]
        assert setup["additional_voice_ids"] == ["m", "z"]
        await send(ws, "ready", sample_rate=48000)
        assert (await read(ws))["speaker_id"] == 2
        while (await read(ws))["type"] != "end_of_stream":
            pass
        await send(ws, "text", text="Wow", stream_id=1, start_s=0.2, stop_s=0.6)
        for i in (2, 0, 1):
            await send(ws, "audio", audio="AQI=", stream_id=i)
        await send(ws, "end_of_stream")

    async with peer(monkeypatch, script, output_format="pcm") as provider:
        events = [
            e
            async for e in provider.dialogue_events(
                lines(), {**VOICES, "Max": "m"}, separate_output_streams=True
            )
        ]
        assert [e.speaker for e in events] == ["Max", "Zoe", "Ada", "Max"]
        assert (events[0].text, events[0].start_s, events[0].stop_s) == ("Wow", 0.2, 0.6)
        assert events[1].audio and events[1].audio.sample_rate == 48000


async def test_closing_the_mix_releases_socket_and_input(monkeypatch: pytest.MonkeyPatch) -> None:
    closed = asyncio.Event()

    async def turns() -> AsyncIterator[DialogueTurn]:
        try:
            yield LINES[0]
            await asyncio.Event().wait()
        finally:
            closed.set()

    async def script(ws: ServerConnection) -> None:
        await read(ws)
        await send(ws, "ready")
        await read(ws)
        await send(ws, "audio", audio="AQI=")
        await ws.wait_closed()

    async with peer(monkeypatch, script) as provider:
        async with aclosing(provider.synthesize_dialogue_stream_input(turns(), VOICES)) as stream:
            assert (await anext(stream)).data
        assert closed.is_set()


async def test_a_listener_at_playback_speed_keeps_the_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answered = asyncio.Event()

    async def script(ws: ServerConnection) -> None:
        await read(ws)
        await send(ws, "ready")
        while (await read(ws))["type"] != "end_of_stream":
            pass
        # Noise: silence would compress to nothing and never fill the socket.
        audio = base64.b64encode(random.Random(1).randbytes(48_000)).decode()
        for _ in range(64):
            await send(ws, "audio", audio=audio)
        await asyncio.wait_for(await ws.ping(), 2)
        answered.set()
        await send(ws, "end_of_stream")

    async with peer(monkeypatch, script) as provider:
        chunks = 0
        async for chunk in provider.synthesize_dialogue_stream(LINES, VOICES):
            # The first chunk plays while all the others wait.
            await answered.wait()
            chunks += bool(chunk.data)
    assert chunks == 64


@pytest.mark.parametrize("mode", ["speaker", "error", "voice", "odd", "early", "rate"])
async def test_bad_messages_are_terminal(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    async def script(ws: ServerConnection) -> None:
        await read(ws)
        if mode == "voice":
            await send(ws, "error", code=1011, message="Embeddings not found for private payload")
            return
        if mode == "error":
            await send(ws, "error", code=1008, message="private payload")
            return
        await send(ws, "ready", sample_rate=48000 if mode == "rate" else 16000)
        if mode == "rate":
            return
        await read(ws)
        if mode == "early":
            await send(ws, "end_of_stream")
        elif mode == "speaker":
            await send(ws, "text", stream_id=9, text="bad", start_s=0.1, stop_s=0.2)
        else:
            await send(ws, "audio", audio="AQ==")
        await ws.wait_closed()

    async with peer(monkeypatch, script) as provider:
        with pytest.raises(RuntimeError) as err:
            await provider.synthesize_dialogue(LINES, VOICES)
        assert "private payload" not in str(err.value)
        if mode == "voice":
            assert "voice is unavailable" in str(err.value)


async def test_invalid_script_refused_before_connect(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        pytest.fail("unexpected connection")

    monkeypatch.setattr(client, "connect", fail)
    provider = GradiumTTSProvider(GradiumTTSConfig(api_key="fixture"))
    for turns in (
        [],
        LINES[:1],
        [*LINES, DialogueTurn(speaker="Missing", text="Yes")],
        [*LINES, DialogueTurn(speaker="Ada", text="Yes", style="unknown")],
    ):
        with pytest.raises(ValueError):
            await provider.synthesize_dialogue(turns, VOICES)
    for voices in ({"A": "a"}, {**VOICES, "B": "b", "C": "c"}, {**VOICES, "Ada": "default"}):
        with pytest.raises(ValueError):
            await anext(provider.synthesize_dialogue_stream_input(lines(), voices))


async def test_unknown_late_speaker_aborts_before_sending_the_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def turns() -> AsyncIterator[DialogueTurn]:
        yield LINES[0]
        yield DialogueTurn(speaker="Missing", text="Invalid.")

    async def script(ws: ServerConnection) -> None:
        await read(ws)
        await send(ws, "ready")
        assert (await read(ws))["speaker_id"] == 1
        assert [msg async for msg in ws] == []

    async with peer(monkeypatch, script) as provider:
        with pytest.raises(ValueError, match="Unmapped"):
            await anext(provider.synthesize_dialogue_stream_input(turns(), VOICES))


async def test_radio_show_exports_audio_and_word_times(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from examples import radio_orbite

    async def script(ws: ServerConnection) -> None:
        setup = await read(ws)
        assert setup["output_format"] == "pcm_48000"
        await send(ws, "ready", sample_rate=48000)
        for name, _, _ in radio_orbite.SCRIPT:
            assert (await read(ws))["speaker_id"] == sorted(radio_orbite.VOICES).index(name)
        assert (await read(ws))["type"] == "end_of_stream"
        await send(ws, "text", stream_id=0, text="Bonsoir", start_s=0.1, stop_s=0.4)
        await send(ws, "audio", audio="AQI=")
        await send(ws, "end_of_stream")

    monkeypatch.setenv("GRADIUM_API_KEY", "fixture")
    monkeypatch.setenv("GRADIUM_REGION", "us")
    output = tmp_path / "radio"
    async with peer(monkeypatch, script):
        await radio_orbite.main(
            argparse.Namespace(topic=None, model="", output=output, tracks=False)
        )
    assert json.loads((output / "words.json").read_text())[0]["speaker"] == "Chloé"
    with wave.open(str(output / "mix.wav")) as wav:
        assert wav.getframerate() == 48000 and wav.getnframes() == 1


async def test_radio_writer_preserves_partial_names_and_last_word() -> None:
    from examples.radio_orbite import parse_lines

    async def tokens() -> AsyncIterator[str]:
        for token in ("Chlo", "é|Bon", "soir.\nM", "ax|Salut."):
            yield token

    assert [(t.speaker, t.text) async for t in parse_lines(tokens())] == [
        ("Chloé", "Bonsoir."),
        ("Max", "Salut."),
    ]
