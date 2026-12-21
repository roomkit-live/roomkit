"""A tool a turn opened stays open on the next ones (RFC §6.4, RMK-345, RMK-2630).

Where the provider holds a tool declared but unseen, the result that made it
callable is replayed in the next turns' history with its reference. The
declaration, the head of the prefix a provider caches, does not change, and
the model reads no call it did not make.
"""

from __future__ import annotations

from typing import Any

import pytest

from roomkit import RoomKit
from roomkit.channels.ai import AIChannel
from roomkit.models.channel import ChannelBinding, RetryPolicy
from roomkit.models.context import RoomContext
from roomkit.models.delivery import STANDALONE, InboundMessage
from roomkit.models.enums import ChannelCategory, ChannelType, EventType
from roomkit.models.event import TextContent, ToolCallContent
from roomkit.models.room import Room
from roomkit.providers.ai.base import AIContext, AIResponse, AITool, ProviderError
from roomkit.providers.ai.mock import MockAIProvider
from roomkit.providers.anthropic import AnthropicAIProvider, AnthropicConfig
from roomkit.skills import SkillRegistry
from roomkit.store import ConversationStore, InMemoryStore
from tests.conftest import make_event
from tests.test_deferred_tools import (
    _CATALOGUE,
    _DONE,
    _FIXTURES,
    FailingHolder,
    HoldingProvider,
    _declaration,
    _results,
    _round,
    _searching,
    _served,
    _tool,
    _turn,
)
from tests.test_framework import SimpleChannel
from tests.test_providers.chat_http import Chat
from tests.tool_loop_modes import respond

_REVEAL = _round("c0", "find_tools", {"query": "track shipment", "max_results": 1})
_ACTIVATE = _round("c0", "activate_skill", {"name": "quote-policy"})


async def _say(channel: AIChannel, *texts: str, store: ConversationStore | None = None) -> None:
    """*texts* said one after the other in a room the agent *channel* is in."""
    kit = RoomKit(store=store or InMemoryStore())
    kit.register_channel(SimpleChannel("sms1"))
    kit.register_channel(channel)
    if await kit.store.get_room("r1") is None:
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "sms1")
        await kit.attach_channel("r1", "ai1", category=ChannelCategory.INTELLIGENCE)
    try:
        for text in texts:
            said = InboundMessage(
                channel_id="sms1", sender_id="u1", content=TextContent(body=text)
            )
            await kit.process_inbound(said, room_id="r1")
    finally:
        await kit.close()


def _references(context: AIContext) -> dict[str, list[str]]:
    """What each tool result of the request makes callable, by its call."""
    return {part.tool_call_id: part.references for part in _results(context)}


async def _wire(context: AIContext) -> dict[str, Any]:
    config = AnthropicConfig(api_key="k", model="claude-haiku-5-5", enable_prompt_caching=False)
    return await Chat(AnthropicAIProvider, config).capture(
        context.model_copy(update={"room": None})
    )


def _skilled(provider: MockAIProvider, **kwargs: Any) -> AIChannel:
    registry = SkillRegistry()
    registry.discover(_FIXTURES)
    return AIChannel("ai1", provider=provider, tool_handler=_served, skills=registry, **kwargs)


async def test_a_later_turn_s_anthropic_request_extends_the_one_before(streaming: bool) -> None:
    provider = HoldingProvider(
        ai_responses=[_REVEAL, _round("c1", "track_shipment"), _DONE, _DONE], streaming=streaming
    )

    await _say(_searching(provider, tools=_CATALOGUE), "go", "again")

    last, later = await _wire(provider.calls[2]), await _wire(provider.calls[3])
    assert later["tools"] == last["tools"]
    sent = [*last["messages"], {"role": "assistant", "content": "done"}]
    assert later["messages"][: len(sent)] == sent
    # The person's words come alone, after no call but the model's own.
    assert later["messages"][len(sent) :] == [{"role": "user", "content": "again"}]
    assert _references(provider.calls[3]) == {"c0": ["track_shipment"], "c1": []}


async def test_a_tool_found_in_one_turn_is_called_at_once_in_the_next(streaming: bool) -> None:
    provider = HoldingProvider(
        ai_responses=[_REVEAL, _DONE, _round("c1", "track_shipment"), _DONE], streaming=streaming
    )

    await _say(_searching(provider, tools=_CATALOGUE), "go", "again")

    [_, served] = _results(provider.calls[3])
    assert (served.tool_call_id, served.is_error) == ("c1", False)
    # Referenced by the history already: its own result does not again.
    assert served.references == []


@pytest.mark.parametrize("pinned", [False, True], ids=["no-tool-search", "pinned"])
async def test_a_tool_a_skill_opened_stays_open(streaming: bool, pinned: bool) -> None:
    """With the skill's own activation, whether the host pins the tool or
    runs no Tool Search."""
    provider = HoldingProvider(
        ai_responses=[_ACTIVATE, _DONE, _round("c1", "inventory"), _DONE], streaming=streaming
    )
    search = {"tool_search": True, "tool_search_pinned": {"lookup", "inventory"}}
    tools = [*_CATALOGUE, _tool("inventory")]

    await _say(_skilled(provider, tools=tools, **(search if pinned else {})), "go", "again")

    assert _declaration(provider.calls[2]) == _declaration(provider.calls[0])
    assert ("inventory", True) in _declaration(provider.calls[2])
    # Open from the history alone: its own call's result references nothing.
    assert _references(provider.calls[3]) == {"c0": ["inventory"], "c1": []}
    assert not _results(provider.calls[3])[-1].is_error


async def test_another_process_declares_the_room_s_tools_the_same(streaming: bool) -> None:
    store = InMemoryStore()
    first = HoldingProvider(ai_responses=[_REVEAL, _DONE], streaming=streaming)
    other = HoldingProvider(ai_responses=[_DONE], streaming=streaming)

    await _say(_searching(first, tools=_CATALOGUE), "go", store=store)
    await _say(_searching(other, tools=_CATALOGUE), "again", store=store)

    assert _declaration(other.calls[0]) == _declaration(first.calls[0])
    assert _references(other.calls[0]) == {"c0": ["track_shipment"]}


async def test_a_tool_whose_result_left_the_history_is_shown(streaming: bool) -> None:
    provider = HoldingProvider(ai_responses=[_REVEAL, *[_DONE] * 4], streaming=streaming)
    channel = _searching(provider, tools=_CATALOGUE, max_context_events=2)

    await _say(channel, "go", "and", "then", "again")

    *_, third, fourth = provider.calls
    assert _results(third) == []
    assert ("track_shipment", False) in _declaration(third)
    assert _declaration(fourth) == _declaration(third)


class _Overflowing(HoldingProvider):
    """Refuses its fifth request as too long for the model."""

    async def generate(self, context: AIContext) -> AIResponse:
        if len(self.calls) == 4:
            self.calls.append(context.model_copy(update={"messages": [*context.messages]}))
            raise ProviderError("too long", provider="holding", context_overflow=True)
        return await super().generate(context)


@pytest.mark.parametrize(
    ("opening", "opened", "search"),
    [
        (_REVEAL, "track_shipment", {"tool_search": True, "tool_search_pinned": {"lookup"}}),
        (_ACTIVATE, "inventory", {}),
    ],
    ids=["found", "a-skill-opened"],
)
async def test_a_request_replayed_after_an_overflow_shows_the_open_tools(
    streaming: bool, opening: AIResponse, opened: str, search: dict[str, Any]
) -> None:
    """The compaction summarized away the result that referenced them: the
    model calls them in the replay itself."""
    script = [opening, _DONE, _DONE, _DONE, _round("c1", opened), _DONE]
    provider = _Overflowing(ai_responses=script, streaming=streaming)
    channel = _skilled(provider, tools=[*_CATALOGUE, _tool("inventory")], **search)

    await _say(channel, "go", "and", "then", "again")

    refused, replayed, after = provider.calls[4:]
    assert (opened, True) in _declaration(refused)
    assert (opened, False) in _declaration(replayed)
    assert (opened, False) in _declaration(after)
    assert [(part.tool_call_id, part.is_error) for part in _results(after)] == [("c1", False)]


async def test_a_tool_withdrawn_since_is_referenced_no_more(streaming: bool) -> None:
    provider = HoldingProvider(ai_responses=[_REVEAL, _DONE, _DONE], streaming=streaming)
    channel = _searching(provider, tools=_CATALOGUE)
    await _say(channel, "go", store=(store := InMemoryStore()))
    left = [tool for tool in _CATALOGUE if tool.name != "track_shipment"]

    await _say(_searching(provider, tools=left), "again", store=store)

    assert _references(provider.calls[2]) == {"c0": []}


async def test_a_skill_closed_since_shows_no_tool_it_gates(streaming: bool) -> None:
    provider = HoldingProvider(ai_responses=[_ACTIVATE, _DONE, _DONE], streaming=streaming)
    channel = _skilled(provider, tools=[_tool("lookup"), _tool("inventory")])
    kit = RoomKit()
    kit.register_channel(SimpleChannel("sms1"))
    kit.register_channel(channel)
    await kit.create_room(room_id="r1")
    await kit.attach_channel("r1", "sms1")
    await kit.attach_channel("r1", "ai1", category=ChannelCategory.INTELLIGENCE)
    said = InboundMessage(channel_id="sms1", sender_id="u1", content=TextContent(body="go"))
    await kit.process_inbound(said, room_id="r1")
    channel._skill_activation.deactivate("r1", "quote-policy")

    await kit.process_inbound(said, room_id="r1")
    await kit.close()

    assert _references(provider.calls[2]) == {"c0": []}
    assert ("inventory", True) in _declaration(provider.calls[2])


async def test_a_provider_that_cannot_hold_receives_the_open_tools_shown(streaming: bool) -> None:
    fallback = MockAIProvider(ai_responses=[_DONE], streaming=streaming)
    holder = HoldingProvider(ai_responses=[_REVEAL, _DONE], streaming=streaming)
    retry = RetryPolicy(max_retries=0)
    channel = _searching(holder, fallback=fallback, retry_policy=retry, tools=_CATALOGUE)
    store = InMemoryStore()
    await _say(channel, "go", store=store)
    failing = FailingHolder(streaming=streaming)
    channel = _searching(failing, fallback=fallback, retry_policy=retry, tools=_CATALOGUE)

    await _say(channel, "again", store=store)

    declared = _declaration(fallback.calls[0])
    assert ("track_shipment", False) in declared
    assert all(not held for _, held in declared)
    assert _references(fallback.calls[0]) == {"c0": []}


def test_a_call_that_opened_nothing_writes_no_references() -> None:
    opened = ToolCallContent(tool_name="find_tools", tool_id="c0", references=["track_shipment"])

    assert ToolCallContent.model_validate(opened.model_dump()) == opened
    assert "references" not in ToolCallContent(tool_name="lookup", tool_id="c1").model_dump()


async def test_a_standalone_turn_opens_no_gate_the_room_opened(streaming: bool) -> None:
    """RFC §10.1.1: a skill activated in the room is the room's working state,
    which a standalone instruction does not read: its gated tool stays shut."""
    provider = MockAIProvider(
        ai_responses=[_ACTIVATE, _DONE, _round("c1", "inventory"), _DONE], streaming=streaming
    )
    ch = _skilled(provider)
    tools: list[AITool] = [_tool("lookup"), _tool("inventory")]
    await _turn(ch, tools)
    binding = ChannelBinding(
        channel_id="ai1",
        room_id="r1",
        channel_type=ChannelType.AI,
        category=ChannelCategory.INTELLIGENCE,
        metadata={"tools": [tool.model_dump() for tool in tools]},
    )
    instruction = make_event(
        room_id="r1",
        body="Summarize.",
        channel_id="sms1",
        type=EventType.INSTRUCTION,
        metadata={STANDALONE: True},
    )

    run = await respond(ch, instruction, binding, RoomContext(room=Room(id="r1")))

    assert run.calls[0].failed and "gated" in str(run.calls[0].result)
