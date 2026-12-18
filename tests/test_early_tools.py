"""Local reads during structured generation (RFC §6.4, §21.3)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest

from roomkit import (
    Agent,
    AIChannel,
    ChannelCategory,
    EventType,
    InboundMessage,
    RoomKit,
    TextContent,
    WebSocketChannel,
)
from roomkit.models.steering import Cancel
from roomkit.providers.ai.base import (
    AIContext,
    AITool,
    ProviderError,
    StreamDone,
    StreamEvent,
    StreamTextDelta,
    StreamToolCall,
    StreamToolCallDelta,
)
from roomkit.providers.ai.mock import MockAIProvider
from roomkit.tools import ExclusiveToolGroup
from tests.test_tool_concurrency import _tools
from tests.test_tool_policy_exemptions import _calls, _turn
from tests.tool_loop_modes import run_tool_loop


class _Paused(MockAIProvider):
    def __init__(self, *names: str, fail: bool = False, fragments: bool = False) -> None:
        super().__init__(
            streaming=True,
            ai_responses=_calls(*[(name, {}) for name in names]),
            tool_call_delta_chunks=2 if fragments else 0,
        )
        self.at_fragment = asyncio.Event()
        self.complete = asyncio.Event()
        self.paused = asyncio.Event()
        self.finish = asyncio.Event()
        self.fail = fail

    async def _scripted_events(self, context: AIContext) -> AsyncIterator[StreamEvent]:
        async for event in super()._scripted_events(context):
            if isinstance(event, StreamToolCallDelta):
                self.at_fragment.set()
            if isinstance(event, StreamToolCall) and self.at_fragment.is_set():
                await self.complete.wait()
            if isinstance(event, StreamDone) and len(self.calls) == 1:
                self.paused.set()
                await self.finish.wait()
                if self.fail:
                    raise ProviderError("stream interrupted")
            yield event


async def test_only_a_complete_read_starts_and_a_barrier_waits_for_it() -> None:
    model = _Paused("read", "save", "refresh", fragments=True)
    entered = asyncio.Event()
    release = asyncio.Event()
    seen: list[str] = []

    async def handler(name: str, arguments: dict[str, Any]) -> str:
        seen.append(name)
        if name == "read":
            entered.set()
            await release.wait()
        return name

    agent = Agent(
        "ai1",
        provider=model,
        tool_handler=handler,
        early_tools={"read", "save", "refresh"},
        tool_concurrency={"save": "sequential"},
    )
    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        run = tasks.create_task(_turn(agent, _tools("read", "save", "refresh")))
        await model.at_fragment.wait()
        assert not seen
        model.complete.set()
        await model.paused.wait()
        await entered.wait()
        assert seen == ["read"]
        model.finish.set()
        release.set()
    assert seen == ["read", "save", "refresh"]
    assert [call.result for call in run.result().calls] == seen


@pytest.mark.parametrize(
    "case", ["default", "unlisted", "stateful", "sequential", "exclusive", "budget"]
)
async def test_first_ineligible_call_holds_the_rest(case: str) -> None:
    model = _Paused("first", "tail")
    tools = _tools("first", "tail")
    options: dict[str, Any] = {"early_tools": {"first", "tail"}}
    if case == "default":
        options.clear()
    elif case == "unlisted":
        options["early_tools"] = {"tail"}
    elif case == "stateful":
        tools[0]["changes_state"] = True
    elif case == "budget":
        options["turn_budget_tokens"] = 1000
    else:
        options["tool_concurrency"] = {
            "first": "sequential" if case == "sequential" else ExclusiveToolGroup()
        }
    seen: list[str] = []

    async def handler(name: str, arguments: dict[str, Any]) -> str:
        assert model.finish.is_set()
        seen.append(name)
        return name

    channel = AIChannel("ai1", provider=model, tool_handler=handler, **options)
    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        run = tasks.create_task(_turn(channel, tools))
        await model.paused.wait()
        assert not seen
        model.finish.set()
    assert sorted(seen) == ["first", "tail"]
    assert [call.result for call in run.result().calls] == ["first", "tail"]


@pytest.mark.parametrize("cut", ["cancel", "failure", "reader"])
async def test_interrupted_generation_joins_pending_reads(cut: str) -> None:
    model = _Paused("read", fail=cut == "failure")
    entered = asyncio.Event()
    closed = asyncio.Event()

    async def handler(name: str, arguments: dict[str, Any]) -> str:
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            closed.set()
        return name

    channel = AIChannel("ai1", provider=model, early_tools={"read"}, tool_handler=handler)
    async with asyncio.timeout(5):
        task = asyncio.create_task(_turn(channel, _tools("read")))
        await entered.wait()
        await model.paused.wait()
        if cut == "failure":
            model.finish.set()
            with pytest.raises(ProviderError, match="stream interrupted"):
                await task
        elif cut == "cancel":
            channel.steer(Cancel(reason="stop"), room_id="r1")
            result = await task
            assert result.reason == "cancelled"
            assert len(result.calls) == 1 and result.calls[0].failed
        else:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    assert closed.is_set()
    assert len(model.calls) == 1


def test_early_tools_rejects_a_single_string_or_empty_name() -> None:
    for names in ("read", [""]):
        with pytest.raises(ValueError, match="early_tools"):
            AIChannel("ai1", provider=MockAIProvider(), early_tools=names)


async def test_a_cut_keeps_a_completed_read_and_cancels_its_sibling() -> None:
    model = _Paused("ready", "pending")
    entered = asyncio.Event()

    async def handler(name: str, arguments: dict[str, Any]) -> str:
        if name == "pending":
            entered.set()
            await asyncio.Event().wait()
        return name

    channel = AIChannel(
        "ai1", provider=model, early_tools={"ready", "pending"}, tool_handler=handler
    )
    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        run = tasks.create_task(_turn(channel, _tools("ready", "pending")))
        await entered.wait()
        await model.paused.wait()
        channel.steer(Cancel(reason="stop"), room_id="r1")
    ready, pending = run.result().calls
    assert ready.result == "ready" and not ready.failed
    assert pending.failed
    assert len(model.calls) == 1


@pytest.mark.parametrize("case", ["duplicate", "partial", "garbled", "deferred"])
async def test_invalid_or_undeclared_calls_hold_the_tail(case: str) -> None:
    class Invalid(_Paused):
        async def _scripted_events(self, context: AIContext) -> AsyncIterator[StreamEvent]:
            async for event in super()._scripted_events(context):
                if isinstance(event, StreamToolCall) and event.name == "bad":
                    if case == "duplicate":
                        event.id = "c0"
                    elif case in {"partial", "garbled"}:
                        event.partial = True
                        event.garbled = case == "garbled"
                yield event

    model = Invalid("read", "bad", "tail")
    entered = asyncio.Event()
    before_done: list[str] = []

    async def handler(name: str, arguments: dict[str, Any]) -> str:
        if not model.finish.is_set():
            before_done.append(name)
        entered.set()
        return name

    names = ("read", "bad", "tail")
    channel = AIChannel("ai1", provider=model, early_tools=names, tool_handler=handler)
    tools = [
        AITool(name=name, description=name, defer_loading=case == "deferred" and name == "bad")
        for name in names
    ]
    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        run = tasks.create_task(run_tool_loop(channel, AIContext(tools=tools)))
        await entered.wait()
        await model.paused.wait()
        if case == "deferred":
            assert "bad" not in {t.name for t in model.calls[0].tools}
        model.finish.set()
    assert before_done == ["read"]
    assert len(run.result().calls) == 3
    assert run.result().calls[-1].result == "tail"


@pytest.mark.parametrize("early", [set(), {"look"}])
async def test_text_after_the_last_early_call_is_a_message_of_its_own(early: set[str]) -> None:
    class Talks(MockAIProvider):
        async def _scripted_events(self, context: AIContext) -> AsyncIterator[StreamEvent]:
            async for event in super()._scripted_events(context):
                yield event
                if isinstance(event, StreamToolCall):
                    yield StreamTextDelta(text="Checking.")

    async def handler(name: str, arguments: dict[str, Any]) -> str:
        return "ok"

    model = Talks(streaming=True, ai_responses=_calls(("look", {})))
    look = AITool(name="look", description="look", parameters={"type": "object"})
    kit = RoomKit()
    kit.register_channel(WebSocketChannel("ws"))
    kit.register_channel(
        AIChannel("ai", provider=model, tool_handler=handler, tools=[look], early_tools=early)
    )
    await kit.create_room(room_id="r1")
    await kit.attach_channel("r1", "ws")
    await kit.attach_channel("r1", "ai", category=ChannelCategory.INTELLIGENCE)

    async def said() -> list[str]:
        events = await kit.store.list_events("r1")
        mine = [e for e in events if e.source.channel_id == "ai" and e.type == EventType.MESSAGE]
        return [e.content.body for e in mine if isinstance(e.content, TextContent)]

    try:
        await kit.process_inbound(
            InboundMessage(channel_id="ws", sender_id="u", content=TextContent(body="Go")),
            room_id="r1",
        )
        async with asyncio.timeout(2):
            while not any(text.endswith("done") for text in await said()):
                await asyncio.sleep(0.005)
        assert await said() == ["Checking.", "done"]
    finally:
        await kit.close()
