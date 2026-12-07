"""RoomKit -- a tool call an MCP server runs as a task.

A server of MCP 2026-07-28 may answer a tool call with a task: the work goes on
at the server, and the client asks where it stands until it has the result. The
provider does it by itself: the agent's call lasts as long as the task, and the
model reads the tool's result only (RFC §21.2).

What the host sets is how long the call may last: the channel's
``tool_timeouts`` (30 s for each tool by default), and
``tool_loop_timeout_seconds`` for the turn's tools. Past it, the server is told
to cancel the task.

Here ``write_report`` takes a second for each month. The report of two months
is written; the one of a year is past the bound, and the server drops it.

    MCPToolProvider ── stdio ── examples/mcp_servers/reports_server.py
        └── AIChannel(tools=[mcp], tool_timeouts={"write_report": 4})

A scripted model stands in for a real one, so the example runs offline.

Requirements:
    pip install roomkit[mcp]

Run:
    uv run python examples/mcp_tasks.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import log_tool_call, setup_logging

from roomkit import (
    AIChannel,
    ChannelCategory,
    HookTrigger,
    InboundMessage,
    RoomKit,
    TextContent,
    WebSocketChannel,
)
from roomkit.providers.ai import AIResponse, AIToolCall, MockAIProvider
from roomkit.tools import MCPToolProvider

logger = setup_logging("mcp_tasks")

REPORTS_SERVER = Path(__file__).resolve().parent / "mcp_servers" / "reports_server.py"


def scripted_model() -> MockAIProvider:
    """A model that asks for the report it is told about, then says what came of it."""
    responses = []
    for months, says in ((2, "Your report is ready."), (12, "That report takes too long.")):
        call = AIToolCall(id=f"call-{months}", name="write_report", arguments={"months": months})
        responses += [
            AIResponse(content="", finish_reason="tool_calls", tool_calls=[call]),
            AIResponse(content=says, finish_reason="stop"),
        ]
    return MockAIProvider(ai_responses=responses)


async def main() -> None:
    async with MCPToolProvider.from_command(sys.executable, [str(REPORTS_SERVER)]) as mcp:
        # Seconds, to keep the example short: give a real report its minutes.
        agent = AIChannel(
            "analyst",
            provider=scripted_model(),
            tools=[mcp],
            tool_timeouts={"write_report": 4},
        )
        kit = RoomKit()
        kit.register_channel(agent)
        kit.register_channel(WebSocketChannel("customer"))

        @kit.hook(HookTrigger.ON_TOOL_CALL)
        async def show(event, ctx):  # type: ignore[no-untyped-def]
            return log_tool_call(event, label="model", show_result=True)

        await kit.create_room(room_id="room")
        await kit.attach_channel("room", "customer")
        await kit.attach_channel("room", "analyst", category=ChannelCategory.INTELLIGENCE)
        for body in ("The report of the last two months, please", "And of the year"):
            logger.info("customer: %s", body)
            await kit.process_inbound(
                InboundMessage(
                    channel_id="customer", sender_id="ana", content=TextContent(body=body)
                )
            )
        await kit.close()


if __name__ == "__main__":
    asyncio.run(main())
