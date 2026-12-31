"""Tool utilities for bridging external tool systems into RoomKit."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._text import quoted
from roomkit.tools.base import Tool, ToolSource
from roomkit.tools.compose import compose_tool_handlers, extract_tools
from roomkit.tools.concurrency import ExclusiveToolGroup, ToolConcurrency
from roomkit.tools.context import (
    ToolCallContext,
    TurnFootprint,
    current_response_metadata,
    current_tool_actor_id,
    current_tool_allowed_names,
    current_tool_call,
    current_tool_chain_depth,
    current_tool_report,
    current_tool_requester,
    current_tool_room,
    current_tool_room_id,
    current_turn_footprint,
    tool_turn_context,
    turn_report_claim,
    wait_for_steering,
)
from roomkit.tools.external import ExternalToolHandler, PolicyExternalToolHandler, ToolDecision
from roomkit.tools.fence import FENCED_TAGS, fence, named_blocks
from roomkit.tools.human_input import HumanInputHandler, HumanInputToolHandler
from roomkit.tools.policy import RoleOverride, ToolPolicy
from roomkit.tools.repeat import ConsecutiveRounds, ToolRepeatPolicy

if TYPE_CHECKING:
    from roomkit.tools._mcp_questions import MCPAnswer, MCPQuestion, MCPQuestionHandler
    from roomkit.tools.mcp import MCPToolProvider
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "MCPAnswer": "roomkit.tools._mcp_questions",
            "MCPQuestion": "roomkit.tools._mcp_questions",
            "MCPQuestionHandler": "roomkit.tools._mcp_questions",
            "MCPToolProvider": "roomkit.tools.mcp",
        },
    )

__all__ = [
    "FENCED_TAGS",
    "ConsecutiveRounds",
    "ExclusiveToolGroup",
    "ExternalToolHandler",
    "HumanInputHandler",
    "HumanInputToolHandler",
    "MCPAnswer",
    "MCPQuestion",
    "MCPQuestionHandler",
    "MCPToolProvider",
    "PolicyExternalToolHandler",
    "RoleOverride",
    "Tool",
    "ToolCallContext",
    "ToolConcurrency",
    "ToolRepeatPolicy",
    "ToolDecision",
    "ToolPolicy",
    "ToolSource",
    "TurnFootprint",
    "compose_tool_handlers",
    "current_response_metadata",
    "current_tool_actor_id",
    "current_tool_report",
    "current_tool_requester",
    "current_tool_call",
    "current_tool_chain_depth",
    "current_tool_allowed_names",
    "current_tool_room",
    "current_tool_room_id",
    "wait_for_steering",
    "current_turn_footprint",
    "extract_tools",
    "fence",
    "named_blocks",
    "quoted",
    "tool_turn_context",
    "turn_report_claim",
]
