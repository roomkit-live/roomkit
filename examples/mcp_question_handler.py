"""RoomKit -- answer what an MCP server asks before it runs a tool.

A server of MCP 2026-07-28 may need something the model cannot give: a choice,
a confirmation, a page to sign in on. It asks, and the provider's
``question_handler`` answers with an ``MCPAnswer``; the call then goes on, and
the model reads the tool's result only (RFC §21.2).

Here ``cancel_order`` asks why, with a form. The customer answers for the first
order and declines for the second.

    MCPToolProvider(question_handler=ask_customer) ── stdio ── examples/mcp_servers/orders_server.py
        └── AIChannel(tools=[mcp])
              cancel_order ── the server asks ── ask_customer ── the customer

A scripted model and a scripted customer stand in for real ones, so the example
runs offline. An application shows the question on its own interface: which
server asks, its message, and the form or the whole URL.

Requirements:
    pip install roomkit[mcp]

Run:
    uv run python examples/mcp_question_handler.py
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
from roomkit.tools import MCPAnswer, MCPQuestion, MCPToolProvider, current_tool_call

logger = setup_logging("mcp_question_handler")

ORDERS_SERVER = Path(__file__).resolve().parent / "mcp_servers" / "orders_server.py"

CUSTOMER = [
    MCPAnswer.accept({"reason": "wrong item", "note": "I ordered the blue one"}),
    MCPAnswer.decline(),
]
"""What the customer answers, question after question."""


async def ask_customer(question: MCPQuestion) -> MCPAnswer:
    """Show the customer what the server asks, and wait for their answer."""
    call = current_tool_call()
    room = call.room_id if call else None
    logger.info("[%s] %s asks: %s", room, question.server, question.message)
    if question.url is not None:
        # A page: show it whole, and open it only once the customer agrees.
        logger.info("[%s] page to open: %s", room, question.url)
        return MCPAnswer.cancel()
    logger.info("[%s] form: %s", room, list((question.schema or {})["properties"]))
    answer = CUSTOMER.pop(0)
    logger.info("[%s] customer: %s %s", room, answer.action, answer.content or "")
    return answer


def scripted_model() -> MockAIProvider:
    """A model that cancels the order it is told about, then says what came of it."""
    responses = []
    for order in ("A-1042", "A-1043"):
        call = AIToolCall(id=order, name="cancel_order", arguments={"order": order})
        responses += [
            AIResponse(content="", finish_reason="tool_calls", tool_calls=[call]),
            AIResponse(content="That is done.", finish_reason="stop"),
        ]
    return MockAIProvider(ai_responses=responses)


async def main() -> None:
    async with MCPToolProvider.from_command(
        sys.executable, [str(ORDERS_SERVER)], label="orders", question_handler=ask_customer
    ) as mcp:
        # A person answers in their own time: give the tool more than 30 s,
        # and the turn's tools more than 5 minutes.
        agent = AIChannel(
            "support",
            provider=scripted_model(),
            tools=[mcp],
            tool_timeouts={"cancel_order": 600},
            tool_loop_timeout_seconds=900,
        )
        kit = RoomKit()
        kit.register_channel(agent)
        kit.register_channel(WebSocketChannel("customer"))

        @kit.hook(HookTrigger.ON_TOOL_CALL)
        async def show(event, ctx):  # type: ignore[no-untyped-def]
            return log_tool_call(event, label="model", show_result=True)

        await kit.create_room(room_id="room")
        await kit.attach_channel("room", "customer")
        await kit.attach_channel("room", "support", category=ChannelCategory.INTELLIGENCE)
        for body in ("Cancel order A-1042", "And A-1043"):
            await kit.process_inbound(
                InboundMessage(
                    channel_id="customer", sender_id="ana", content=TextContent(body=body)
                )
            )
        await kit.close()


if __name__ == "__main__":
    asyncio.run(main())
