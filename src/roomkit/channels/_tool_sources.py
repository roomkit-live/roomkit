"""The host's tools as a channel was given them: definitions and tool sources.

A channel's ``tools`` may hold :class:`~roomkit.tools.ToolSource` objects
beside its definitions and :class:`~roomkit.tools.Tool` objects: a source is
read at the start of each turn, and the turn declares its tools where the
source stands among the others (RFC §21.2), as tools that arrive with the
turn (RFC §21.1, One tool per name). The source whose definition the turn
kept serves the calls of that name, through its own handler, before any
handler the host gave: a name is declared and served by one server.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from roomkit.providers.ai.base import AITool
from roomkit.tools.base import ToolSource
from roomkit.tools.compose import ToolHandler, extract_tools

logger = logging.getLogger("roomkit.channels.ai")


@dataclass(frozen=True, slots=True)
class TurnHostTools:
    """The host's tools for one turn, and which source gave each of them."""

    tools: list[AITool]
    owners: dict[int, ToolHandler]
    """The handler of the source that gave each tool, by the definition's id."""

    def routes(self, declared: Sequence[AITool]) -> dict[str, ToolHandler]:
        """The handler serving each name the turn *declared* from a source:
        the one whose definition the turn kept."""
        return {tool.name: self.owners[id(tool)] for tool in declared if id(tool) in self.owners}


class HostTools:
    """The host's tools in the order given: each a definition, or a source."""

    def __init__(self, entries: Sequence[AITool | ToolSource], channel_id: str) -> None:
        self._entries = list(entries)
        self._channel_id = channel_id
        self._handlers = {
            id(entry): entry.as_tool_handler()
            for entry in self._entries
            if not isinstance(entry, AITool)
        }

    @property
    def definitions(self) -> list[AITool]:
        """The definitions given as such, which every turn declares."""
        return [entry for entry in self._entries if isinstance(entry, AITool)]

    @property
    def sources(self) -> list[ToolSource]:
        """The tool sources, read at the start of each turn."""
        return [entry for entry in self._entries if not isinstance(entry, AITool)]

    async def for_turn(self) -> TurnHostTools:
        """The host's tools for the turn starting now: each source read, its
        tools where it stands. A source that fails to answer gives none, with
        a warning: the turn goes on with the others."""
        sources = self.sources
        if not sources:
            return TurnHostTools(self.definitions, {})
        read = await asyncio.gather(
            *(source.current_tools() for source in sources), return_exceptions=True
        )
        given = dict(zip(map(id, sources), read, strict=True))
        tools: list[AITool] = []
        owners: dict[int, ToolHandler] = {}
        for position, entry in enumerate(self._entries):
            if isinstance(entry, AITool):
                tools.append(entry)
                continue
            current = given[id(entry)]
            if isinstance(current, BaseException):
                if not isinstance(current, Exception):
                    raise current
                self._warn_failed(position, entry, current)
                continue
            for tool in current:
                tools.append(tool)
                owners[id(tool)] = self._handlers[id(entry)]
        return TurnHostTools(tools, owners)

    def _warn_failed(self, position: int, source: object, error: Exception) -> None:
        logger.warning(
            "Channel %s: the tool source at tools[%d] (%s) gave no tools for the turn (%s: %s)",
            self._channel_id,
            position,
            type(source).__name__,
            type(error).__name__,
            error,
        )


def host_tools(
    tools: Sequence[Any] | None, channel_id: str
) -> tuple[HostTools, ToolHandler | None]:
    """The host's tools as given, and the handler composed of the handlers
    its :class:`~roomkit.tools.Tool` objects carry. A tool source's handler is
    not among them: each turn routes the names it declared from a source to
    that source (:meth:`TurnHostTools.routes`)."""
    given = list(tools or [])
    others = [tool for tool in given if not isinstance(tool, ToolSource)]
    definitions, handler = extract_tools(others) if others else ([], None)
    # extract_tools gives one definition per item, in order.
    remaining = iter(definitions)
    entries = [tool if isinstance(tool, ToolSource) else next(remaining) for tool in given]
    return HostTools(entries, channel_id), handler
