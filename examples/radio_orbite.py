"""Radio Orbite, a two-host show with a French script or a live local writer.

Set GRADIUM_API_KEY and run `uv run --extra gradium python examples/radio_orbite.py`.
Use --tracks to export aligned stems. With --topic, a local Ollama model
writes the show one line at a time (install roomkit[ollama] too).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
import wave
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing
from pathlib import Path

from roomkit import DialogueTurn
from roomkit.voice.tts import GradiumTTSConfig, GradiumTTSProvider

logger = logging.getLogger("roomkit.radio_orbite")
VOICES = {"Chloé": "rIYDMY3dLccdauWA", "Max": "x7b22W95zSLZopBh"}
SCRIPT = [
    ("Chloé", "Bonsoir Montréal. Ici Radio Orbite. Max, tu entends quelque chose ?", "whispering"),
    ("Max", "Oui, le voisin qui passe son aspirateur.", None),
    (
        "Chloé",
        "[laughter] Je te parle du ciel ! On vient de recevoir un signal,[[ah oui]] écoute bien.",
        None,
    ),
    (
        "Max",
        "Trois bips courts, trois bips longs, trois bips courts. C'est un appel au secours !",
        "surprised",
    ),
    ("Chloé", "Ou alors, on a oublié de couper le micro du studio voisin.", None),
    ("Max", "Attends, je reconnais le son. C'est mon téléphone.", None),
    ("Chloé", "Premier contact établi. Tu devrais répondre.", "playful"),
]


async def parse_lines(tokens: AsyncIterator[str]) -> AsyncGenerator[DialogueTurn]:
    """Keep partial words and speaker names together until a whole line arrives."""
    buffer = ""
    async for token in tokens:
        buffer += token
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            if line.strip():
                yield parse_line(line)
        if len(buffer) > 1000:
            raise ValueError("The writer did not finish a line")
    if buffer.strip():
        yield parse_line(buffer)


def parse_line(line: str) -> DialogueTurn:
    name, _, text = line.partition("|")
    if name.strip() not in VOICES or not text.strip() or len(line) > 1000:
        raise ValueError("Expected a short Chloé|... or Max|... line")
    return DialogueTurn(speaker=name.strip(), text=text.strip())


async def show(topic: str | None, model: str) -> AsyncGenerator[DialogueTurn]:
    if not topic:
        for name, text, style in SCRIPT:
            yield DialogueTurn(speaker=name, text=text, style=style)
        return

    from roomkit.providers.ai import AIContext, AIMessage
    from roomkit.providers.ollama import OllamaAIProvider, OllamaConfig

    writer = OllamaAIProvider(OllamaConfig(model=model))
    context = AIContext(
        messages=[AIMessage(role="user", content=topic)],
        system_prompt=(
            "Write a lively French radio show in eight short lines on this topic. "
            "Alternate Chloé and Max. Start each line with Chloé| or Max|. "
            "Use plain text only. No title, commentary or markup."
        ),
    )
    try:
        async with aclosing(parse_lines(writer.generate_stream(context))) as lines:
            async for line in lines:
                yield line
    finally:
        await writer.close()


def save(directory: Path, tracks: dict[str, bytearray], words: list[dict[str, object]]) -> None:
    directory.mkdir(parents=True, exist_ok=False)
    for name, samples in tracks.items():
        with wave.open(str(directory / f"{name}.wav"), "wb") as wav:
            wav.setparams((1, 2, 48000, 0, "NONE", ""))
            wav.writeframes(samples)
    (directory / "words.json").write_text(
        json.dumps(words, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


async def main(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory. {args.output} already exists.")
    provider = GradiumTTSProvider(
        GradiumTTSConfig(
            api_key=os.environ["GRADIUM_API_KEY"],
            region=os.getenv("GRADIUM_REGION", "us"),
            output_format="pcm",
            turn_gap=6,
            padding_bonus=-0.75,
        )
    )
    tracks: dict[str, bytearray] = {}
    words: list[dict[str, object]] = []
    start = time.monotonic()
    try:
        events = provider.dialogue_events(
            show(args.topic, args.model), VOICES, separate_output_streams=args.tracks
        )
        async with aclosing(events) as stream:
            async for event in stream:
                if event.audio is not None:
                    if not tracks:
                        logger.info("First audio after %.2f seconds", time.monotonic() - start)
                    tracks.setdefault(event.speaker or "mix", bytearray()).extend(event.audio.data)
                elif event.text is not None:
                    words.append(
                        dict(
                            speaker=event.speaker,
                            start_s=event.start_s,
                            stop_s=event.stop_s,
                            text=event.text,
                        )
                    )
                    logger.info("%.2f  %s  %s", event.start_s, event.speaker, event.text)
        await asyncio.to_thread(save, args.output, tracks, words)
        logger.info("Saved %s", args.output)
    finally:
        await provider.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tracks", action="store_true", help="Write a WAV per host instead of the mix"
    )
    parser.add_argument("--topic", help="Ask Ollama to write the show live")
    parser.add_argument("--model", default="llama3.2", help="Installed Ollama model")
    parser.add_argument("--output", type=Path, default=Path("radio-orbite"))
    asyncio.run(main(parser.parse_args()))
