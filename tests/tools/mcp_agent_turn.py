"""An agent's turn that calls one tool, for the tests of MCP tools."""

from __future__ import annotations

from typing import Any

from roomkit import (
    AIChannel,
    ChannelCategory,
    InboundMessage,
    RoomKit,
    TextContent,
    WebSocketChannel,
)
from roomkit.providers.ai import AIResponse, AIToolCall, MockAIProvider


async def agent_turn(tool: str, arguments: dict[str, Any], **channel: Any) -> list[Any]:
    """The requests of a model that calls *tool* once, in the room ``room``."""
    tool_call = AIToolCall(id="1", name=tool, arguments=arguments)
    model = MockAIProvider(
        ai_responses=[
            AIResponse(content="", finish_reason="tool_calls", tool_calls=[tool_call]),
            AIResponse(content="Done.", finish_reason="stop"),
        ]
    )
    kit = RoomKit()
    kit.register_channel(AIChannel("support", provider=model, **channel))
    kit.register_channel(WebSocketChannel("customer"))
    await kit.create_room(room_id="room")
    await kit.attach_channel("room", "customer")
    await kit.attach_channel("room", "support", category=ChannelCategory.INTELLIGENCE)
    content = TextContent(body="Please")
    await kit.process_inbound(
        InboundMessage(channel_id="customer", sender_id="ana", content=content)
    )
    await kit.close()
    return model.calls
