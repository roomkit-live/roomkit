"""Gradium Full-Duplex TTS. One socket per script, with bounded input lookahead."""

from __future__ import annotations

import asyncio
import base64
import json
import math
from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from roomkit.voice.base import AudioChunk
from roomkit.voice.tts.streaming import _closing
from roomkit.voice.voices import DialogueTurn, check_dialogue

if TYPE_CHECKING:
    from websockets.asyncio.client import ClientConnection

    from roomkit.voice.tts.gradium import GradiumTTSConfig

_STYLES = frozenset(
    [
        "affectionate",
        "angry",
        "assertive",
        "disappointed",
        "disgusted",
        "dramatic",
        "embarrassed",
        "flirtatious",
        "frustrated",
        "guilty",
        "happy",
        "hesitant",
        "playful",
        "sad",
        "sarcastic",
        "screaming",
        "shouting",
        "soothing",
        "surprised",
        "whispering",
        "apologetic",
        "bored",
        "calm",
        "confused",
        "curious",
        "encouraging",
        "excited",
        "mumbling",
        "nostalgic",
        "proud",
        "relieved",
        "none",
    ]
)
_RATES = {f"pcm_{n}": n for n in (8000, 16000, 22050, 24000, 44100, 48000)}
_RATES.update(pcm=48000, wav=48000)


@dataclass(frozen=True, slots=True)
class GradiumDialogueEvent:
    """One audio chunk or one timed word. Only mixed audio has no speaker."""

    speaker: str | None
    start_s: float | None
    stop_s: float | None
    audio: AudioChunk | None = None
    text: str | None = None


def rate(config: GradiumTTSConfig) -> int:
    if config.output_format not in _RATES:
        raise ValueError("Gradium dialogue requires PCM or WAV")
    return _RATES[config.output_format]


def _validate(turn: DialogueTurn, cast: Mapping[str, str]) -> None:
    if turn.speaker not in cast:
        raise ValueError("Unmapped dialogue speaker")
    if not turn.text.strip():
        raise ValueError("Empty dialogue line")
    if turn.style is not None and turn.style not in _STYLES:
        raise ValueError("Unsupported Gradium dialogue style")


def script(turns: Sequence[DialogueTurn], voices: Mapping[str, str]) -> dict[str, str]:
    names = check_dialogue(turns, voices, max_speakers=3, provider="GradiumTTS")
    cast = {name: voices[name] for name in names}
    for turn in turns:
        _validate(turn, cast)
    return cast


def _setup(config: GradiumTTSConfig, cast: Mapping[str, str], separate: bool) -> dict[str, Any]:
    if config.region not in ("us", "eu"):
        raise ValueError("Invalid Gradium region")
    if not 2 <= len(cast) <= 3 or any(
        not name.strip() or not voice.strip() or voice == "default" for name, voice in cast.items()
    ):
        raise ValueError("Gradium dialogue needs two or three named speakers with voice IDs")
    opts = dict(config.json_config or {})
    for key, value in (
        ("turn_gap", config.turn_gap),
        ("padding_bonus", config.padding_bonus),
        ("temp", config.temperature),
        ("cfg_coef", config.cfg_coef),
        ("rewrite_rules", config.rewrite_rules),
    ):
        if value is not None:
            opts.setdefault(key, value)
    gap = opts.get("turn_gap", 0)
    if type(gap) is not int or not 0 <= gap <= 250:
        raise ValueError("turn_gap must be an integer from 0 to 250")
    padding = opts.get("padding_bonus", 0)
    if type(padding) not in (int, float) or not -2 <= padding <= 5:
        raise ValueError("padding_bonus must be between -2 and 5")
    if opts.get("only_audio"):
        raise ValueError("Gradium dialogue requires JSON messages")
    opts["separate_output_streams"] = separate
    first, *others = cast.values()
    return dict(
        type="setup",
        model_name="full-duplex-tts",
        voice_id=first,
        additional_voice_ids=others,
        output_format=f"pcm_{rate(config)}",
        json_config=opts,
    )


async def _send(ws: ClientConnection, message: dict[str, Any]) -> None:
    async with asyncio.timeout(10):
        await ws.send(json.dumps(message, allow_nan=False))


async def _receive(ws: ClientConnection) -> dict[str, Any]:
    raw = await ws.recv()
    if not isinstance(raw, str):
        raise RuntimeError("Expected Gradium JSON")
    msg = json.loads(raw)
    if not isinstance(msg, dict):
        raise RuntimeError("Invalid Gradium message")
    if msg.get("type") == "error":
        # Free-form server messages can echo the request.
        reason = msg.get("message")
        if isinstance(reason, str) and "embeddings not found" in reason.lower():
            raise RuntimeError("A Gradium voice is unavailable for this model")
        code = msg.get("code")
        raise RuntimeError(f"Gradium refused dialogue (code {code if type(code) is int else 0})")
    return msg


def _seconds(value: Any) -> float | None:
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise RuntimeError("Invalid Gradium timestamp")
    return float(value)


def _event(
    msg: dict[str, Any], names: list[str], separate: bool, hz: int
) -> GradiumDialogueEvent | None:
    kind = msg.get("type")
    if kind not in ("audio", "text"):
        return None
    speaker = None
    if separate or kind == "text":
        index = msg.get("stream_id")
        if type(index) is not int or not 0 <= index < len(names):
            raise RuntimeError("Invalid Gradium speaker index")
        speaker = names[index]
    start, stop = _seconds(msg.get("start_s")), _seconds(msg.get("stop_s"))
    if start is not None and stop is not None and stop < start:
        raise RuntimeError("Reversed Gradium timestamps")
    if kind == "text":
        if start is None or stop is None or not isinstance(msg.get("text"), str):
            raise RuntimeError("Malformed Gradium word")
        return GradiumDialogueEvent(speaker, start, stop, text=msg["text"])
    if not isinstance(msg.get("audio"), str):
        raise RuntimeError("Missing Gradium audio")
    data = base64.b64decode(msg["audio"], validate=True)
    if not data:
        return None
    if len(data) % 2:
        raise RuntimeError("Incomplete Gradium PCM sample")
    chunk = AudioChunk(
        data=data, sample_rate=hz, timestamp_ms=None if start is None else round(start * 1000)
    )
    return GradiumDialogueEvent(speaker, start, stop, audio=chunk)


async def _exchange(
    ws: ClientConnection,
    turns: AsyncIterator[DialogueTurn],
    cast: dict[str, str],
    separate: bool,
    hz: int,
) -> AsyncGenerator[GradiumDialogueEvent]:
    names = list(cast)
    previous = None
    heard = False
    line: asyncio.Future[DialogueTurn] | None = asyncio.ensure_future(anext(turns))
    response = asyncio.create_task(_receive(ws))
    try:
        while True:
            if line is not None:
                await asyncio.wait((line, response), return_when=asyncio.FIRST_COMPLETED)
                if line.done():
                    try:
                        turn = line.result()
                    except StopAsyncIteration:
                        if previous is None:
                            raise ValueError("Empty dialogue") from None
                        await _send(ws, {"type": "end_of_stream"})
                        line = None
                    else:
                        _validate(turn, cast)
                        style = turn.style
                        if previous == turn.speaker and style is None:
                            style = "none"
                        text = f"[{style}] {turn.text}" if style else turn.text
                        await _send(
                            ws,
                            {
                                "type": "text",
                                "speaker_id": names.index(turn.speaker),
                                "text": text,
                            },
                        )
                        previous = turn.speaker
                        line = asyncio.ensure_future(anext(turns))
                    if not response.done():
                        continue
            msg = await asyncio.wait_for(response, timeout=60)
            if msg.get("type") == "end_of_stream":
                if line is not None or not heard:
                    raise RuntimeError("Gradium ended dialogue prematurely")
                return
            event = _event(msg, names, separate, hz)
            if event:
                heard |= event.audio is not None
                yield event
            response = asyncio.create_task(_receive(ws))
    finally:
        tasks = [response] if line is None else [response, line]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def events(
    config: GradiumTTSConfig,
    turns: AsyncIterator[DialogueTurn],
    cast: dict[str, str],
    separate: bool,
) -> AsyncGenerator[GradiumDialogueEvent]:
    from websockets.asyncio.client import connect
    from websockets.exceptions import WebSocketException

    async with _closing(turns):
        setup = _setup(config, cast, separate)
        url = f"wss://{config.region}.api.gradium.ai/api/speech/tts"
        try:
            async with connect(
                url,
                additional_headers={"x-api-key": config.api_key},
                open_timeout=10,
                close_timeout=2,
                # A listener takes the audio at playback speed. Left in the
                # socket, it would hold back both sides' keepalive until one
                # of them gives the connection up.
                max_queue=None,
            ) as ws:
                await _send(ws, setup)
                ready = await asyncio.wait_for(_receive(ws), timeout=10)
                hz = rate(config)
                if ready.get("type") != "ready" or ready.get("sample_rate", hz) != hz:
                    raise RuntimeError("Invalid Gradium dialogue setup response")
                async with aclosing(_exchange(ws, turns, cast, separate, hz)) as stream:
                    async for event in stream:
                        yield event
        except WebSocketException:
            raise RuntimeError("Gradium dialogue connection failed") from None


async def mix(
    config: GradiumTTSConfig, turns: AsyncIterator[DialogueTurn], cast: dict[str, str]
) -> AsyncGenerator[AudioChunk]:
    async with aclosing(events(config, turns, cast, False)) as stream:
        async for event in stream:
            if event.audio is not None:
                yield event.audio
    yield AudioChunk(data=b"", sample_rate=rate(config), is_final=True)
