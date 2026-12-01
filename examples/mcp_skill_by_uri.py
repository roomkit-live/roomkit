"""RoomKit -- activate a skill an MCP server points to by its URI, listed or not.

Under the MCP Skills extension a server's listing may be partial or empty:
it proves no skill missing. Its instructions may name a skill by the URI of
its ``SKILL.md`` instead. The model activates that skill by the server's label,
a colon and the URI; the registry asks the server for its entry with
``skills/get``, then reads and verifies its ``SKILL.md`` as for a listed skill
(RFC §24.7).

    MCPToolProvider ── stdio ── examples/mcp_servers/skills_server.py
        └── SkillRegistry.add_mcp_server(mcp, "shop")   lists no skill
              └── AIChannel(skills=registry, server_instructions=...)
                    activate_skill("shop:skill://refunds/SKILL.md")  →  shop:refunds

A scripted model stands in for a real one, so the example runs offline.

Requirements:
    pip install roomkit[mcp]

Run:
    uv run python examples/mcp_skill_by_uri.py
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
from roomkit.skills import SkillRegistry
from roomkit.tools import MCPToolProvider

logger = setup_logging("mcp_skill_by_uri")

SKILLS_SERVER = Path(__file__).resolve().parent / "mcp_servers" / "skills_server.py"


def scripted_model(skill_uri: str) -> MockAIProvider:
    """A model that activates the skill the server's instructions name, then answers."""
    activate = AIToolCall(
        id="activate", name="activate_skill", arguments={"name": f"shop:{skill_uri}"}
    )
    return MockAIProvider(
        ai_responses=[
            AIResponse(content="", finish_reason="tool_calls", tool_calls=[activate]),
            AIResponse(content="What is your order number?", finish_reason="stop"),
        ]
    )


async def main() -> None:
    async with MCPToolProvider.from_command(sys.executable, [str(SKILLS_SERVER)]) as mcp:
        registry = SkillRegistry()
        listed = await registry.add_mcp_server(mcp, "shop")
        logger.info("Skills the server lists: %d", listed)
        logger.info("Its instructions: %s", mcp.instructions)

        agent = AIChannel(
            "support",
            provider=scripted_model("skill://refunds/SKILL.md"),
            skills=registry,
            server_instructions={"shop": mcp.instructions or ""},
        )
        kit = RoomKit()
        kit.register_channel(agent)
        kit.register_channel(WebSocketChannel("member"))

        @kit.hook(HookTrigger.ON_TOOL_CALL)
        async def show(event, ctx):  # type: ignore[no-untyped-def]
            return log_tool_call(event, label="model", show_result=True)

        await kit.create_room(room_id="room")
        await kit.attach_channel("room", "member")
        await kit.attach_channel("room", "support", category=ChannelCategory.INTELLIGENCE)
        await kit.process_inbound(
            InboundMessage(
                channel_id="member", sender_id="u1", content=TextContent(body="I want a refund")
            )
        )
        logger.info("Active in the room, under its name: %s", agent.active_skill_names("room"))
        await kit.close()


if __name__ == "__main__":
    asyncio.run(main())
