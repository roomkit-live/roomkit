"""Talk to Qwen Audio Live with a microphone and headphones.

Set DASHSCOPE_API_KEY and run from the repository root:
    uv run --extra websocket --extra local-audio python examples/realtime_voice_local_qwen.py

Ask how many black umbrellas are in stock to hear the example tool's answer.
QWEN_REGION defaults to ap-southeast-1. QWEN_VOICE selects a Qwen voice and
QWEN_BACKEND_MODEL selects the hosted reasoning model (default qwen4-max).
Press Ctrl+C to end the session.
"""

from __future__ import annotations

import asyncio
import os
from contextlib import AsyncExitStack
from typing import Any

from shared import require_env, run_until_stopped, setup_logging

from roomkit import RealtimeVoiceChannel, RoomKit
from roomkit.voice.backends import LocalAudioBackend
from roomkit.voice.realtime import QwenLiveConfig, QwenLiveProvider

logger = setup_logging("realtime_voice_local_qwen")

STOCK = {
    "name": "lookup_stock",
    "description": "Return the number of black umbrellas in the demo warehouse.",
    "parameters": {"type": "object", "properties": {}, "required": []},
}


async def lookup(name: str, arguments: dict[str, Any]) -> str:
    if name != "lookup_stock":
        raise ValueError(f"Unknown tool {name}")
    logger.info("lookup_stock returned 37 black umbrellas")
    return '{"black_umbrellas": 37}'


async def main() -> None:
    key = require_env("DASHSCOPE_API_KEY")["DASHSCOPE_API_KEY"]
    region = os.getenv("QWEN_REGION", "ap-southeast-1")
    if region not in ("ap-southeast-1", "cn-beijing"):
        raise ValueError("QWEN_REGION must be ap-southeast-1 or cn-beijing")
    provider = QwenLiveProvider(
        QwenLiveConfig(
            api_key=key,
            region=region,
            frontend_tools=True,
            backend_model=os.getenv("QWEN_BACKEND_MODEL", "qwen4-max"),
        )
    )
    # With headphones the microphone can stay open while Qwen speaks.
    transport = LocalAudioBackend(
        input_sample_rate=16000,
        output_sample_rate=24000,
        block_duration_ms=20,
        mute_mic_during_playback=False,
    )
    channel = RealtimeVoiceChannel(
        "voice",
        provider=provider,
        transport=transport,
        voice=os.getenv("QWEN_VOICE", "yunshu"),
        tools=[STOCK],
        tool_handler=lookup,
        system_prompt="Answer briefly in the user's language. For black umbrella inventory, "
        "call lookup_stock directly and read the quantity aloud. Delegate arithmetic.",
    )
    async with AsyncExitStack() as cleanup:
        kit = RoomKit()
        cleanup.push_async_callback(kit.close)
        kit.register_channel(channel)
        await kit.create_room(room_id="qwen-demo")
        await kit.attach_channel("qwen-demo", "voice")
        await channel.start_session("qwen-demo", "local-user", connection=None)
        logger.info("Qwen is listening. Ask about black umbrellas. Ctrl+C ends the session.")
        await run_until_stopped(kit, cleanup=cleanup.aclose)


if __name__ == "__main__":
    asyncio.run(main())
