"""The host's tools as a channel was given them: definitions and tool sources.

A channel's ``tools`` may hold :class:`~roomkit.tools.ToolSource` objects
beside its definitions and :class:`~roomkit.tools.Tool` objects: a source is
read at the start of each turn, and the turn declares its tools where the
source stands among the others (RFC §21.2). Its handler serves their calls,
after the host's own handler.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from typing import Any

from roomkit.providers.ai.base import AITool
from roomkit.tools.base import ToolSource
from roomkit.tools.compose import ToolHandler, compose_tool_handlers, extract_tools

logger = logging.getLogger("roomkit.channels.ai")


class HostTools:
    """The host's tools in the order given: each a definition, or a source."""

    def __init__(self, entries: Sequence[AITool | ToolSource], channel_id: str) -> None:
        self._entries = list(entries)
        self._channel_id = channel_id

    @property
    def definitions(self) -> list[AITool]:
        """The definitions given as such, which every turn declares."""
        return [entry for entry in self._entries if isinstance(entry, AITool)]

    @property
    def sources(self) -> list[ToolSource]:
        """The tool sources, read at the start of each turn."""
        return [entry for entry in self._entries if not isinstance(entry, AITool)]

    async def for_turn(self) -> list[AITool]:
        """The host's tools for the turn starting now: each source read, its
        tools where it stands. A source that fails to answer gives none, with
        a warning: the turn goes on with the others."""
        sources = self.sources
        if not sources:
            return self.definitions
        read = await asyncio.gather(
            *(source.current_tools() for source in sources), return_exceptions=True
        )
        given = dict(zip(map(id, sources), read, strict=True))
        tools: list[AITool] = []
        for entry in self._entries:
            if isinstance(entry, AITool):
                tools.append(entry)
                continue
            current = given[id(entry)]
            if isinstance(current, BaseException):
                if not isinstance(current, Exception):
                    raise current
                logger.warning(
                    "Channel %s: tool source %s gave no tools for the turn (%s: %s)",
                    self._channel_id,
                    type(entry).__name__,
                    type(current).__name__,
                    current,
                )
                continue
            tools.extend(current)
        return tools


def host_tools(
    tools: Sequence[Any] | None, channel_id: str
) -> tuple[HostTools, ToolHandler | None]:
    """The host's tools as given, and the handler composed of the handlers
    its :class:`~roomkit.tools.Tool` objects and tool sources carry, in that
    order."""
    given = list(tools or [])
    sources = [tool for tool in given if isinstance(tool, ToolSource)]
    others = [tool for tool in given if not isinstance(tool, ToolSource)]
    definitions, handler = extract_tools(others) if others else ([], None)
    # extract_tools gives one definition per item, in order.
    remaining = iter(definitions)
    entries = [tool if isinstance(tool, ToolSource) else next(remaining) for tool in given]
    handlers = [handler] if handler is not None else []
    handlers.extend(source.as_tool_handler() for source in sources)
    if not handlers:
        return HostTools(entries, channel_id), None
    composed = handlers[0] if len(handlers) == 1 else compose_tool_handlers(*handlers)
    return HostTools(entries, channel_id), composed
