"""Tool protocol for unified tool registration across all channels.

A Tool bundles a definition (schema) with a handler (implementation),
so channels can accept tool objects directly instead of requiring
separate ``tools`` and ``tool_handler`` parameters.

Example::

    from roomkit import AIChannel
    from roomkit.tools import compose_tool_handlers
    from roomkit.video import DescribeWebcamTool

    webcam = DescribeWebcamTool(vision, device=0)

    # Pass tool objects directly — definitions and handler are extracted
    ai = AIChannel("ai", provider=provider, tools=[webcam])
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from roomkit.providers.ai.base import AITool
    from roomkit.tools.compose import ToolHandler


@runtime_checkable
class Tool(Protocol):
    """Protocol for objects that combine a tool definition with a handler.

    Any object with a ``definition`` property (returning the tool schema
    dict) and an async ``handler`` method (matching the unified
    ``ToolHandler`` signature) satisfies this protocol.

    Existing tool classes like :class:`DescribeScreenTool`,
    :class:`DescribeWebcamTool`, and :class:`ListWebcamsTool` already
    implement this protocol — no changes needed.
    """

    @property
    def definition(self) -> dict[str, Any]:
        """Tool schema dict with ``name``, ``description``, ``parameters``."""
        ...

    async def handler(self, name: str, arguments: dict[str, Any]) -> str:
        """Execute the tool and return a result string."""
        ...


@runtime_checkable
class ToolSource(Protocol):
    """Tools a channel reads again at the start of each turn (RFC §21.2).

    Given among a channel's ``tools``, a source is asked for its tools as
    the turn starts, :meth:`current_tools`, and the calls of those tools go
    to its :meth:`as_tool_handler`. An :class:`~roomkit.tools.MCPToolProvider`
    is one: it lists its server's tools again when the listing it holds is
    stale, so a tool the server adds is offered from the next turn on::

        async with MCPToolProvider.from_url(url) as mcp:
            ai = AIChannel("ai", provider=provider, tools=[mcp, my_tool])

    Its tools are the turn's: a tool under a name the channel serves itself,
    or one given twice, is left out of the turn with a warning, as are the
    tools a turn brings (RFC §21.1).
    """

    async def current_tools(self) -> list[AITool]:
        """The tools to offer the turn starting now."""
        ...

    def as_tool_handler(self) -> ToolHandler:
        """The handler that serves the calls of the tools it gives."""
        ...
