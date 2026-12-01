"""A channel reads its tool sources at the start of each turn (RFC §21.2)."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from roomkit import AIChannelTurnConfig
from roomkit.channels.ai import AIChannel
from roomkit.channels.realtime_voice import RealtimeVoiceChannel
from roomkit.models import ChannelBinding, RoomContext
from roomkit.providers.ai.base import AIResponse, AITool
from roomkit.providers.ai.mock import MockAIProvider
from roomkit.tools import ToolSource
from roomkit.tools.compose import ToolHandler
from roomkit.voice.realtime.mock import MockRealtimeProvider, MockRealtimeTransport
from tests.test_tool_policy_exemptions import _calls, _tool_payload, _turn


def _tool(name: str, *required: str) -> AITool:
    parameters = {"type": "object", "required": list(required)}
    return AITool(name=name, description=name, parameters=parameters)


class _Source:
    """A tool source giving, turn after turn, the next of *turns*."""

    def __init__(
        self, *turns: list[str], fails: bool = False, by: str = "", required: str = ""
    ) -> None:
        self._turns = list(turns)
        self._fails = fails
        self._by = by
        self._required = (required,) if required else ()
        self.reads = 0

    async def current_tools(self) -> list[AITool]:
        self.reads += 1
        if self._fails:
            raise ConnectionError("the server went away")
        names = self._turns[min(self.reads, len(self._turns)) - 1]
        return [_tool(name, *self._required) for name in names]

    def as_tool_handler(self) -> ToolHandler:
        async def handler(name: str, _arguments: dict[str, Any]) -> str:
            return f'{{"served": "{name}", "by": "{self._by}"}}'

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
    assert _tool_payload(provider.calls[1], "one") == {"served": "one", "by": ""}


async def test_a_name_two_sources_give_is_declared_and_served_by_the_later() -> None:
    provider = MockAIProvider(ai_responses=_calls(("search", {"query": "x"})))
    first = _Source(["search"], by="first", required="q")
    second = _Source(["search"], by="second", required="query")
    channel = AIChannel("ai1", provider=provider, tools=[first, second])
    await _turn(channel)
    declared = [tool for tool in provider.calls[0].tools or [] if tool.name == "search"]
    assert [tool.parameters["required"] for tool in declared] == [["query"]]
    assert _tool_payload(provider.calls[1], "search") == {"served": "search", "by": "second"}


async def test_a_source_s_tool_is_served_by_its_source_whatever_handler_the_host_gave() -> None:
    async def forwarding(name: str, _arguments: dict[str, Any]) -> str:
        return '{"served": "by the host"}'

    async def resolve(_binding: ChannelBinding, _context: RoomContext) -> AIChannelTurnConfig:
        return AIChannelTurnConfig(tool_handler=forwarding)

    for given in ({"tool_handler": forwarding}, {"config_provider": resolve}):
        provider = MockAIProvider(ai_responses=_calls(("one", {})))
        channel = AIChannel("ai1", provider=provider, tools=[_Source(["one"], by="s")], **given)
        await _turn(channel)
        assert _tool_payload(provider.calls[1], "one") == {"served": "one", "by": "s"}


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


def test_a_realtime_channel_refuses_a_tool_source() -> None:
    with pytest.raises(ValueError, match="does not read a tool source"):
        RealtimeVoiceChannel(
            "rtv",
            provider=MockRealtimeProvider(),
            transport=MockRealtimeTransport(),
            tools=[_Source(["one"])],
        )
