"""Local reads during structured generation (RFC §6.4, §21.3)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest

from roomkit import Agent, AIChannel
from roomkit.models.steering import Cancel
from roomkit.providers.ai.base import (
    AIContext,
    ProviderError,
    StreamDone,
    StreamEvent,
    StreamToolCall,
    StreamToolCallDelta,
)
from roomkit.providers.ai.mock import MockAIProvider
from roomkit.tools import ExclusiveToolGroup
from tests.test_tool_concurrency import _tools
from tests.test_tool_policy_exemptions import _calls, _turn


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
