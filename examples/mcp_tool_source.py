"""RoomKit -- an MCP server's new tools offered from the next turn on.

An MCPToolProvider given among an AIChannel's ``tools`` is a tool source: the
channel reads it at the start of each turn, and the provider lists its
server's tools again when the listing it holds is stale, its ``ttlMs``
elapsed or a change announced (RFC §21.2). Here the server adds
``issue_refund`` once a customer is verified, and announces it: the model is
offered it at the next turn, and its call runs on the server.

    MCPToolProvider ── stdio ── examples/mcp_servers/refunds_server.py
        └── AIChannel(tools=[mcp])      read at the start of each turn
              turn 1: verify_customer   the server adds issue_refund
              turn 2: issue_refund      offered, and served

A scripted model stands in for a real one, so the example runs offline.

Requirements:
    pip install roomkit[mcp]

Run:
    uv run python examples/mcp_tool_source.py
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

logger = setup_logging("mcp_tool_source")

REFUNDS_SERVER = Path(__file__).resolve().parent / "mcp_servers" / "refunds_server.py"


def call(name: str, **arguments: str) -> AIResponse:
    tool_call = AIToolCall(id=name, name=name, arguments=arguments)
    return AIResponse(content="", finish_reason="tool_calls", tool_calls=[tool_call])


def scripted_model() -> MockAIProvider:
    """A model that verifies the customer, then, the next turn, refunds."""
    return MockAIProvider(
        ai_responses=[
            call("verify_customer", email="ana@example.com"),
            AIResponse(content="You are verified. Which order?", finish_reason="stop"),
            call("issue_refund", order="A-1042"),
            AIResponse(content="Order A-1042 is refunded.", finish_reason="stop"),
        ]
    )


async def main() -> None:
    async with MCPToolProvider.from_command(sys.executable, [str(REFUNDS_SERVER)]) as mcp:
        model = scripted_model()
        agent = AIChannel("support", provider=model, tools=[mcp])
        kit = RoomKit()
        kit.register_channel(agent)
        kit.register_channel(WebSocketChannel("member"))

        @kit.hook(HookTrigger.ON_TOOL_CALL)
        async def show(event, ctx):  # type: ignore[no-untyped-def]
            return log_tool_call(event, label="model", show_result=True)

        await kit.create_room(room_id="room")
        await kit.attach_channel("room", "member")
        await kit.attach_channel("room", "support", category=ChannelCategory.INTELLIGENCE)
        for body in ("I want a refund, I'm ana@example.com", "Order A-1042"):
            await kit.process_inbound(
                InboundMessage(channel_id="member", sender_id="u1", content=TextContent(body=body))
            )
        for turn, index in (("first", 0), ("second", 2)):
            offered = [tool.name for tool in model.calls[index].tools or []]
            logger.info("Tools the %s turn offered: %s", turn, offered)
        await kit.close()


if __name__ == "__main__":
    asyncio.run(main())
