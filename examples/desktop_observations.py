"""Open Alice's contact and verify the resulting heading with a real RoomKit turn.

Run `uv run python examples/desktop_observations.py` without credentials.
The provider and desktop are simulated. The tool loop, hooks and replay are real.
The artificial delays make overlap visible and are not a benchmark.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from time import perf_counter
from typing import Any

from roomkit import (
    Agent,
    ChannelCategory,
    HookResult,
    HookTrigger,
    InboundMessage,
    RoomContext,
    RoomKit,
    TextContent,
    ToolRoundEvent,
    WebSocketChannel,
)
from roomkit.providers.ai import (
    AIContext,
    AITool,
    AIToolResultPart,
    MockAIProvider,
    StreamDone,
    StreamEvent,
    StreamTextDelta,
    StreamToolCall,
)

logger = logging.getLogger("contacts")
TOOLS = [
    AITool(name="read_window", description="Read the visible heading."),
    AITool(name="lookup", description="Find Alice's contact number in the directory."),
    AITool(name="click", description="Open Alice's contact.", changes_state=True),
]


class Contacts(MockAIProvider):
    """Scripted model that records exactly what each request can see."""

    def __init__(self) -> None:
        super().__init__(streaming=True)
        self.start = perf_counter()
        self.trace: list[dict[str, Any]] = []
        self.requests: list[list[str]] = []

    def note(self, event: str, value: str = "") -> None:
        ms = round(1000 * (perf_counter() - self.start))
        self.trace.append({"ms": ms, "event": event, "value": value})
        logger.info("%4d ms   %-22s %s", ms, event, value)

    async def generate_structured_stream(self, context: AIContext) -> AsyncIterator[StreamEvent]:
        results = [
            part.as_text()
            for message in context.messages
            if isinstance(message.content, list)
            for part in message.content
            if isinstance(part, AIToolResultPart)
        ]
        self.requests.append(results)
        if len(self.requests) == 1:
            self.note("stream")
            for tool in TOOLS:
                await asyncio.sleep(0.06)
                self.note("call", tool.name)
                yield StreamToolCall(id=tool.name, name=tool.name)
            await asyncio.sleep(0.12)
            self.note("stream_end")
            yield StreamDone(finish_reason="tool_calls")
        elif len(self.requests) == 2:
            self.note("model", " | ".join(results))
            # The click only acknowledged dispatch. This scripted model asks
            # for verification explicitly. RoomKit never retries a click.
            yield StreamToolCall(id="verify", name="read_window")
            yield StreamDone(finish_reason="tool_calls")
        else:
            self.note("verified", results[-1])
            yield StreamTextDelta(text=f"Visible heading: {results[-1]}")
            yield StreamDone(finish_reason="stop")


async def run(*, early: bool, invalidate: bool, barrier: bool = True) -> list[dict[str, Any]]:
    """Return a timeline for one isolated simulated desktop."""
    model = Contacts()
    heading = "Contacts"
    clicked = asyncio.Event()
    audit: list[list[str]] = []

    async def desktop(name: str, arguments: dict[str, Any]) -> str:
        nonlocal heading
        model.note("start", name)
        if name == "read_window":
            captured = heading
            if captured == "Contacts" and not barrier:
                await clicked.wait()  # Deliberately deliver an old snapshot late.
            await asyncio.sleep(0.16 if captured == "Contacts" else 0.05)
            result = captured
        elif name == "lookup":
            await asyncio.sleep(0.12)
            result = "Alice #42"
        elif name == "click":
            await asyncio.sleep(0.04)
            heading = "Alice"
            clicked.set()
            result = "ack"
        else:
            raise ValueError(name)
        model.note("end", f"{name} → {result}")
        return result

    kit = RoomKit()
    kit.register_channel(WebSocketChannel("user"))
    kit.register_channel(
        Agent(
            "assistant",
            provider=model,
            tools=TOOLS,
            tool_handler=desktop,
            early_tools={"read_window", "lookup"} if early else set(),
            tool_concurrency={"click": "sequential"} if barrier else {},
            tool_invalidation={"click": {"read_window"}} if invalidate else {},
        )
    )

    @kit.hook(HookTrigger.AFTER_TOOL_ROUND)
    async def observe(event: ToolRoundEvent, ctx: RoomContext) -> HookResult:
        data = [r.as_text() for r in event.results]
        audit.append(data)
        model.note("audit", " | ".join(data))
        return HookResult.allow()

    try:
        await kit.create_room(room_id="demo")
        await kit.attach_channel("demo", "user")
        await kit.attach_channel("demo", "assistant", category=ChannelCategory.INTELLIGENCE)
        model.start = perf_counter()
        async with asyncio.timeout(10):
            await kit.process_inbound(
                InboundMessage(
                    channel_id="user",
                    sender_id="ada",
                    content=TextContent(body="Open Alice's contact and verify its heading."),
                )
            )
        assert audit == [["Contacts", "Alice #42", "ack"], ["Alice"]]
        old, lookup, click = model.requests[1]
        assert old.startswith("[stale_tool_result]") if invalidate else old == "Contacts"
        assert (lookup, click) == ("Alice #42", "ack")
        assert model.requests[2][-1] == "Alice"
        return model.trace
    finally:
        await kit.close()


async def main() -> None:
    for early, invalidate, barrier in [
        (False, False, True),
        (True, False, True),
        (True, True, True),
        (True, True, False),
    ]:
        logger.info("early=%s   invalidate=%s   barrier=%s", early, invalidate, barrier)
        await run(early=early, invalidate=invalidate, barrier=barrier)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logger.setLevel(logging.INFO)
    asyncio.run(main())
