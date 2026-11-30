"""Exercise a real Qwen Audio Live session through a RoomKit voice channel.

Set DASHSCOPE_API_KEY for Singapore (or set QWEN_REGION=cn-beijing).
Run with roomkit[websocket] and an ffmpeg build with the flite filter:

    python examples/realtime_qwen_live_probe.py duplex --wav /tmp/qwen.wav
    python examples/realtime_qwen_live_probe.py frontend
    python examples/realtime_qwen_live_probe.py hosted

Only the participant is simulated. The microphone streams synthetic speech
and silence in 20 ms frames. A WAV contains exactly what reached the participant.
Hosted uses a typed user turn to measure reasoning independently of ASR.
The report checks the answer in the assistant transcript and measures audible
PCM delivered to the participant. Play the WAV to verify what was spoken.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import struct
import subprocess
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from roomkit import RealtimeVoiceChannel, RoomKit
from roomkit.providers.ai import ProviderError
from roomkit.voice import VoiceSession
from roomkit.voice.realtime import (
    MockRealtimeTransport,
    QwenLiveConfig,
    QwenLiveProvider,
)

logger = logging.getLogger(__name__)
COUNT = "Please count slowly in English from one to thirty."
INTERRUPTION = "Stop counting. What color is a banana?"
STOCK = "Please look up the exact inventory of black umbrellas in our warehouse."
SUM = "What is thirteen times three hundred and twenty-seven?"
TOOL = {
    "name": "lookup_stock",
    "description": "Look up the current count of black umbrellas in the warehouse.",
    "parameters": {"type": "object", "properties": {}, "required": []},
}
PROMPTS = {
    "duplex": "Speak English. Count slowly when asked. Listen to the user's next question.",
    "frontend": "Speak English. Always call your frontend function lookup_stock directly for "
    "inventory. Do not delegate. Speak the quantity in the result.",
    "hosted": "Delegate all arithmetic to the backend. Speak the answer in English.",
}


def pcm16_has_activity(frame: bytes) -> bool:
    """Measure overlap only for frames with energy above -60 dBFS."""
    samples = len(frame) // 2
    energy = sum(value * value for (value,) in struct.iter_unpack("<h", frame))
    return energy > samples * (32768 * 0.001) ** 2


def synthesize(text: str) -> bytes:
    """Only the fixed sentences above enter ffmpeg's filter language."""
    return subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"flite=text={text}:voice=slt",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "s16le",
            "-",
        ],
        check=True,
        capture_output=True,
    ).stdout


@dataclass
class Evidence:
    user: str = ""
    assistant: str = ""
    overlap_audio_bytes: int = 0
    active_audio_bytes: int = 0
    transport_bytes: int = 0
    calls: list[str] = field(default_factory=list)
    targets: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)

    def transcribe(self, session: VoiceSession, text: str, role: str, final: bool) -> None:
        if final:
            logger.info("%s: %s", role, text)
        elif role == "user":
            self.user += text
        else:
            self.assistant += text

    def has_answer(self, case: str) -> bool:
        text = self.assistant.casefold()
        if case == "duplex":
            return bool(re.search(r"\byellow\b", text))
        expected = (
            ("4251", "four thousand two hundred fifty one")
            if case == "hosted"
            else ("37", "thirty seven")
        )
        return any(
            number.replace(",", "").replace("-", " ").replace(" and ", " ") in expected
            for number in NUMBERS.findall(text)
        )


# Match whole numeric expressions so a wrong result such as 137 or one hundred
# thirty-seven cannot satisfy the inventory check.
WORD = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
    r"fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|"
    r"sixty|seventy|eighty|ninety|hundred|thousand|million|billion|point|minus|negative)"
)
NUMBERS = re.compile(rf"(?<!\w)[+-]?\d+(?:[.,]\d+)*(?!\w)|\b{WORD}(?:[ -]+(?:and[ -]+)?{WORD})*\b")


async def stream(
    case: str,
    provider: QwenLiveProvider,
    transport: MockRealtimeTransport,
    session: VoiceSession,
    clips: list[bytes],
    evidence: Evidence,
) -> None:
    loop = asyncio.get_running_loop()
    started = loop.time()
    voiced_at: float | None = None
    last_voiced: float | None = None
    second_started = False
    during_second = False
    offset = 0
    clip = clips[0]

    def audio(_: VoiceSession, data: bytes) -> None:
        nonlocal voiced_at, last_voiced
        if pcm16_has_activity(data):
            if voiced_at is None:
                voiced_at = loop.time()
            last_voiced = loop.time()
            if during_second:
                evidence.overlap_audio_bytes += len(data)

    provider.on_audio(audio)
    if case == "hosted":
        result = await provider.inject_text(session, SUM)
        if result.status != "sent":
            raise RuntimeError(f"Qwen did not accept the calculation: {result.reason}")
    answer_at: float | None = None
    for tick in range(1600):
        await asyncio.sleep(max(0, started + tick * 0.02 - loop.time()))
        if not second_started and offset >= len(clip) and len(clips) == 2:
            interrupt = (
                case == "duplex" and voiced_at is not None and loop.time() - voiced_at >= 0.3
            )
            if interrupt:
                clip, offset, second_started = clips[1], 0, True
        frame = bytes(640)
        if tick >= 15 and offset < len(clip):
            frame = clip[offset : offset + 640].ljust(640, b"\0")
            offset += 640
        during_second = case == "duplex" and second_started and pcm16_has_activity(frame)
        await transport.simulate_client_audio(session, frame)
        if evidence.errors:
            break
        if evidence.has_answer(case):
            if answer_at is None:
                answer_at = loop.time()
            # Subtitles can complete seconds before the corresponding audio.
            if last_voiced and loop.time() - answer_at >= 5 and loop.time() - last_voiced >= 1:
                break


def clips_for(case: str) -> list[bytes]:
    if case == "hosted":
        return [b""]
    if case == "duplex":
        return [synthesize(COUNT), synthesize(INTERRUPTION)]
    return [synthesize(STOCK)]


async def probe(case: str, clips: list[bytes]) -> tuple[Evidence, bytes]:
    evidence = Evidence()
    region = os.getenv("QWEN_REGION", "ap-southeast-1")
    if region not in ("ap-southeast-1", "cn-beijing"):
        raise ValueError("Unsupported QWEN_REGION")
    provider = QwenLiveProvider(
        QwenLiveConfig(
            os.environ["DASHSCOPE_API_KEY"],
            region=region,
            backend_model=os.getenv("QWEN_BACKEND_MODEL", "qwen4-max"),
            frontend_tools=case == "frontend",
        )
    )
    provider.on_transcription(evidence.transcribe)
    provider.on_error(lambda s, code, msg: evidence.errors.append(f"{code}: {msg}"))
    provider.on_usage(lambda s, usage: evidence.usage.update(usage))
    provider.on_delegation(lambda s, task, target: evidence.targets.append(target))

    async def lookup(name: str, arguments: dict[str, Any]) -> str:
        evidence.calls.append(name)
        return "There are thirty-seven black umbrellas in stock."

    transport = MockRealtimeTransport()
    channel = RealtimeVoiceChannel(
        "qwen",
        provider=provider,
        transport=transport,
        system_prompt=PROMPTS[case],
        tools=[TOOL] if case == "frontend" else None,
        tool_handler=lookup,
    )
    kit = RoomKit()
    try:
        kit.register_channel(channel)
        await kit.create_room(room_id="probe")
        await kit.attach_channel("probe", "qwen")
        session = await channel.start_session("probe", "synthetic-user", connection=None)
        await stream(case, provider, transport, session, clips, evidence)
        await channel.end_session(session)
    finally:
        await kit.close()
    output = b"".join(data for _, data in transport.sent_audio)
    evidence.transport_bytes = len(output)
    evidence.active_audio_bytes = sum(
        len(data) for _, data in transport.sent_audio if pcm16_has_activity(data)
    )
    return evidence, output


def check(case: str, e: Evidence) -> bool:
    if e.errors or not e.has_answer(case) or not e.transport_bytes or not e.active_audio_bytes:
        return False
    if case == "duplex":
        return e.overlap_audio_bytes > 0 and "banana" in e.user.casefold()
    if case == "hosted":
        return "hosted" in e.targets and bool(e.usage.get("backend"))
    return not e.targets and e.calls == ["lookup_stock"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=PROMPTS)
    parser.add_argument("--wav", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        evidence, pcm = asyncio.run(probe(args.case, clips_for(args.case)))
    except ProviderError as exc:
        raise SystemExit(str(exc)) from None
    if args.wav:
        with wave.open(str(args.wav), "wb") as wav:
            wav.setparams((1, 2, 24000, 0, "NONE", "PCM"))
            wav.writeframes(pcm)
    logger.info("%s", json.dumps(asdict(evidence), ensure_ascii=False))
    raise SystemExit(0 if check(args.case, evidence) else 1)
