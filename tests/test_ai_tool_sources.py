"""A channel reads its tool sources at the start of each turn (RFC §21.2)."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from roomkit.channels.ai import AIChannel
from roomkit.providers.ai.base import AIResponse, AITool
from roomkit.providers.ai.mock import MockAIProvider
from roomkit.tools import ToolSource
from roomkit.tools.compose import ToolHandler
from tests.test_tool_policy_exemptions import _calls, _tool_payload, _turn


def _tool(name: str) -> AITool:
    return AITool(name=name, description=name, parameters={"type": "object"})


class _Source:
    """A tool source giving, turn after turn, the next of *turns*."""

    def __init__(self, *turns: list[str], fails: bool = False) -> None:
        self._turns = list(turns)
        self._fails = fails
        self.reads = 0

    async def current_tools(self) -> list[AITool]:
        self.reads += 1
        if self._fails:
            raise ConnectionError("the server went away")
        return [_tool(name) for name in self._turns[min(self.reads, len(self._turns)) - 1]]

    def as_tool_handler(self) -> ToolHandler:
        async def handler(name: str, _arguments: dict[str, Any]) -> str:
            return f'{{"served": "{name}"}}'

        return handler


def _host_names(declared: list[AITool] | None, host: set[str]) -> list[str]:
    return [tool.name for tool in declared or [] if tool.name in host]


async def test_each_turn_declares_what_its_sources_give_where_they_stand() -> None:
    source = _Source(["one"], ["one", "two"])
    assert isinstance(source, ToolSource)
    provider = MockAIProvider(ai_responses=[AIResponse(content="a"), AIResponse(content="b")])
    channel = AIChannel("ai1", provider=provider, tools=[_tool("first"), source, _tool("last")])
    await _turn(channel)
    await _turn(channel)
    host = {"first", "one", "two", "last"}
    assert _host_names(provider.calls[0].tools, host) == ["first", "one", "last"]
    assert _host_names(provider.calls[1].tools, host) == ["first", "one", "two", "last"]
    assert channel.extra_tools == [_tool("first"), _tool("last")]


async def test_a_source_s_tool_is_served_by_the_source_s_handler(streaming: bool) -> None:
    provider = MockAIProvider(ai_responses=_calls(("one", {})), streaming=streaming)
    channel = AIChannel("ai1", provider=provider, tools=[_Source(["one"])])
    await _turn(channel)
    assert _tool_payload(provider.calls[1], "one") == {"served": "one"}


async def test_a_source_that_fails_gives_the_turn_none_of_its_tools(
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider = MockAIProvider(ai_responses=[AIResponse(content="a")])
    channel = AIChannel(
        "ai1", provider=provider, tools=[_Source(["one"], fails=True), _tool("kept")]
    )
    with caplog.at_level(logging.WARNING, logger="roomkit.channels.ai"):
        await _turn(channel)
    assert _host_names(provider.calls[0].tools, {"one", "kept"}) == ["kept"]
    assert "gave no tools for the turn (ConnectionError: the server went away)" in caplog.text
