"""RoomKit — a realtime model reads the screenshot a tool returns.

A tool that looks at something (the screen, a camera, a document) answers with
text and images. Whether the voice model sees the image depends on its
provider: one whose model reads the images of a tool's result declares
``supports_tool_result_images`` and gets the parts through
``submit_tool_parts``; any other gets the text, each image an ``[image]``
mark. ``ON_TOOL_CALL`` hooks receive what the model receives.

This example runs the same call against two mock providers, one that reads
images and one that does not, and prints what each received. No API key, no
audio device. With a real provider, OpenAI GPT-Live with ``HostedReasoning``,
OpenAI Realtime on ``gpt-realtime-2.1`` and Gemini Live 3.8 read the image.

Run with:
    uv run python examples/realtime_tool_images.py
"""

from __future__ import annotations

import asyncio
import base64
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from shared import setup_logging

from roomkit import HookExecution, HookResult, HookTrigger, RealtimeVoiceChannel, RoomKit
from roomkit.providers.ai import AIImagePart, AITextPart
from roomkit.voice.realtime import MockRealtimeProvider, MockRealtimeTransport

logger = setup_logging("realtime_tool_images")

TOOLS: list[dict[str, Any]] = [
    {
        "name": "look_at_screen",
        "description": "Capture the screen and look at it",
        "parameters": {"type": "object", "properties": {}},
    }
]

# A 1x1 transparent PNG stands in for a real capture.
PIXEL = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)


async def look_at_screen(name: str, arguments: dict[str, Any]) -> list[AITextPart | AIImagePart]:
    png = base64.b64encode(PIXEL).decode("ascii")
    return [
        AITextPart(text="The screen, captured now."),
        AIImagePart(url=f"data:image/png;base64,{png}", mime_type="image/png"),
    ]


def describe(result: Any) -> str:
    if isinstance(result, list):
        return ", ".join(
            f"text {p.text!r}" if isinstance(p, AITextPart) else f"image ({p.mime_type})"
            for p in result
        )
    return repr(result)


async def run(reads_images: bool) -> None:
    provider = MockRealtimeProvider(tool_result_images=reads_images)
    channel = RealtimeVoiceChannel(
        "voice",
        provider=provider,
        transport=MockRealtimeTransport(),
        tools=TOOLS,
        tool_handler=look_at_screen,
    )
    kit = RoomKit()
    kit.register_channel(channel)
    room = await kit.create_room()
    await kit.attach_channel(room.id, "voice")

    @kit.hook(HookTrigger.ON_TOOL_CALL, execution=HookExecution.SYNC, name="audit")
    async def audit(event: Any, ctx: Any) -> HookResult:
        print(f"   the hook reads  : {describe(event.result)}")
        return HookResult.allow()

    session = await channel.start_session(room.id, "caller-1", connection=None)
    print(f"\nA model that {'reads' if reads_images else 'reads no'} images")
    await provider.simulate_tool_call(session, "c1", "look_at_screen", {})
    await asyncio.sleep(0.1)
    if provider.tool_parts:
        print(f"   the model reads : {describe(provider.tool_parts[-1][2])}")
    else:
        print(f"   the model reads : {provider.tool_results[-1][2]!r}")
    await channel.end_session(session)
    await kit.close()


async def main() -> None:
    await run(reads_images=True)
    await run(reads_images=False)


if __name__ == "__main__":
    asyncio.run(main())
