"""Progress, scheduling and steering of ordinary local tool rounds (§6.4, §21.3)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest

from roomkit import AIChannel, AIResponseEvent
from roomkit.channels import _ai_streaming
from roomkit.models.steering import InjectMessage
from roomkit.models.tool_call import ToolCallEvent, ToolRoundEvent
from roomkit.providers.ai.base import AIContext, AIResponse, StreamEvent
from roomkit.providers.ai.mock import MockAIProvider
from roomkit.tools import (
    ConsecutiveRounds,
    ToolRepeatPolicy,
    current_tool_call,
    wait_for_steering,
)
from roomkit.tools.external import BeforeToolDecision
from tests.test_early_tools import _Paused
from tests.test_tool_concurrency import _tools
from tests.test_tool_policy_exemptions import _calls, _turn


def _reads(streaming: bool, count: int) -> MockAIProvider:
    rounds = [_calls(("read", {"value": 1}))[0] for _ in range(count)]
    return MockAIProvider(streaming=streaming, ai_responses=[*rounds, AIResponse(content="done")])


async def test_barrier_separates_only_matching_calls(streaming: bool) -> None:
    entered = [asyncio.Event() for _ in range(4)]
    release = asyncio.Event()

    async def handler(name: str, args: dict[str, Any]) -> str:
        index = args["index"]
        entered[index].set()
        if index < 2:
            await release.wait()
        return str(index)

    provider = MockAIProvider(
        streaming=streaming, ai_responses=_calls(*[("run", {"index": i}) for i in range(4)])
    )
    ch = AIChannel(
        "ai1",
        provider=provider,
        tool_handler=handler,
        tool_barriers={"run": lambda a: a["index"] == 2},
    )
    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        task = tasks.create_task(_turn(ch, _tools("run")))
        await entered[0].wait()
        await entered[1].wait()
        assert not entered[2].is_set() and not entered[3].is_set()
        release.set()
    assert [c.result for c in task.result().calls] == ["0", "1", "2", "3"]


async def test_rewrite_cannot_acquire_a_barrier(streaming: bool) -> None:
    seen = []

    async def handler(name: str, args: dict[str, Any]) -> str:
        seen.append(args)
        return "ran"

    async def change(event: ToolCallEvent) -> BeforeToolDecision:
        event.arguments["write"] = True
        return BeforeToolDecision(allowed=True)

    provider = MockAIProvider(streaming=streaming, ai_responses=_calls(("run", {"write": False})))
    ch = AIChannel(
        "ai1", provider=provider, tool_handler=handler, tool_barriers={"run": lambda a: a["write"]}
    )
    ch._before_tool_call_hook = change
    run = await _turn(ch, _tools("run"))
    assert not seen
    assert run.calls[0].failed and "changed before it ran" in run.calls[0].result


async def test_conditional_tool_never_starts_early() -> None:
    provider = _Paused("read")
    entered = asyncio.Event()

    async def read(name: str, args: dict[str, Any]) -> str:
        entered.set()
        return "ok"

    ch = AIChannel(
        "ai1",
        provider=provider,
        tool_handler=read,
        early_tools={"read"},
        tool_barriers={"read": lambda _: False},
    )
    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        tasks.create_task(_turn(ch, _tools("read")))
        await provider.paused.wait()
        assert not entered.is_set()
        provider.finish.set()
    assert entered.is_set()


async def test_round_warning_reaches_text_with_a_structured_copy(streaming: bool) -> None:
    async def read(name: str, args: dict[str, Any]) -> str:
        call = current_tool_call()
        assert call is not None
        call.structured_content = {"state": "running"}
        return "pending"

    provider = _reads(streaming, 3)
    ch = AIChannel(
        "ai1",
        provider=provider,
        tool_handler=read,
        tool_repeat_policy=ToolRepeatPolicy.CONSECUTIVE_ROUNDS,
    )
    run = await _turn(ch, _tools("read"))
    results = [
        part
        for message in provider.calls[-1].messages
        if message.role == "tool"
        for part in message.content
    ]
    warned = ["last three tool rounds" in part.result for part in results]
    assert warned == [False, False, True]
    assert all(part.structured_content == {"state": "running"} for part in results)
    assert [call.result for call in run.calls] == ["pending"] * 3


@pytest.mark.parametrize("progress", ["result", "wait", "steer", "hook", "none"])
async def test_round_guard_recognizes_progress(streaming: bool, progress: str) -> None:
    n = 0
    waits = []
    provider = _reads(streaming, 9)

    def is_wait(name: str, args: dict[str, Any], elapsed: float) -> bool:
        waits.append((name, args, elapsed))
        return progress == "wait" and n == 8

    async def read(name: str, args: dict[str, Any]) -> str:
        nonlocal n
        n += 1
        if progress == "steer" and n == 8:
            ch.steer(InjectMessage(content="Continue"), room_id="r1")
        return "new" if progress == "result" and n == 8 else "pending"

    async def after(event: ToolRoundEvent) -> None:
        if progress == "hook" and n == 8:
            event.add_message("Continue")

    ch = AIChannel(
        "ai1",
        provider=provider,
        tool_handler=read,
        tool_repeat_policy=ConsecutiveRounds(is_wait=is_wait),
    )
    ch._after_tool_round_hook = after
    run = await _turn(ch, _tools("read"))
    assert run.reason == ("force_stopped" if progress == "none" else "completed")
    assert n == len(waits) == (8 if progress == "none" else 9)
    assert all(name == "read" and args == {"value": 1} and t >= 0 for name, args, t in waits)
    results = [m.content[0].result for m in provider.calls[-1].messages if m.role == "tool"]
    assert [i for i, value in enumerate(results) if "last three" in value] == [2]


async def test_round_guard_compares_the_whole_answer_behind_a_shortened_copy(
    streaming: bool,
) -> None:
    async def read(name: str, args: dict[str, Any]) -> str:
        return "x" * 100_000

    rounds = [_calls(("read", {}))[0] for _ in range(9)]
    for index, response in enumerate(rounds):
        response.tool_calls[0].id = f"call-{index}"
    provider = MockAIProvider(streaming=streaming, ai_responses=rounds)
    ch = AIChannel(
        "ai1",
        provider=provider,
        tool_handler=read,
        tool_repeat_policy=ToolRepeatPolicy.CONSECUTIVE_ROUNDS,
    )
    run = await _turn(ch, _tools("read"))
    assert (run.reason, len(run.calls)) == ("force_stopped", 8)


@pytest.mark.parametrize("case", ["barrier", "is_wait", "answer"])
async def test_a_host_callback_that_raises_does_not_end_the_turn(
    streaming: bool, case: str
) -> None:
    async def read(name: str, args: dict[str, Any]) -> str:
        if case == "answer":
            call = current_tool_call()
            assert call is not None
            call.structured_content = {"opaque": object()}
        return "ok"

    policy: dict[str, dict[str, Any]] = {
        "barrier": {"tool_barriers": {"read": lambda args: args["missing"]}},
        "is_wait": {"tool_repeat_policy": ConsecutiveRounds(lambda _n, args, _s: args["missing"])},
        "answer": {"tool_repeat_policy": ToolRepeatPolicy.CONSECUTIVE_ROUNDS},
    }
    ch = AIChannel("ai1", provider=_reads(streaming, 1), tool_handler=read, **policy[case])
    run = await _turn(ch, _tools("read"))
    assert run.reason == "completed" and [c.result for c in run.calls] == ["ok"]


async def test_failed_wait_does_not_count_as_progress(streaming: bool) -> None:
    async def fail(name: str, args: dict[str, Any]) -> str:
        raise ValueError("offline")

    ch = AIChannel(
        "ai1",
        provider=_reads(streaming, 8),
        tool_handler=fail,
        tool_repeat_policy=ConsecutiveRounds(is_wait=lambda *_: True),
    )
    run = await _turn(ch, _tools("read"))
    assert run.reason == "force_stopped"
    assert len(run.calls) == 8 and all(c.failed for c in run.calls)


async def test_steering_wait_is_non_consuming_and_cleared_between_rounds(streaming: bool) -> None:
    entries = []
    provider = _reads(streaming, 2)

    async def watch(name: str, args: dict[str, Any]) -> str:
        waiter = asyncio.create_task(wait_for_steering())
        await asyncio.sleep(0)
        entries.append(waiter.done())
        ch.steer(InjectMessage(content=f"step {len(entries)}"), room_id="r1")
        await waiter
        await wait_for_steering()
        return "ok"

    ch = AIChannel("ai1", provider=provider, tool_handler=watch)
    async with asyncio.timeout(5):
        await _turn(ch, _tools("read"))
    assert entries == [False, False]
    messages = [m.content for m in provider.calls[-1].messages if m.role == "user"]
    assert messages[-2:] == ["step 1", "step 2"]


async def test_wait_outside_a_tool_is_cancellable() -> None:
    wait = asyncio.create_task(wait_for_steering())
    await asyncio.sleep(0)
    assert not wait.done()
    wait.cancel()
    with pytest.raises(asyncio.CancelledError):
        await wait


async def test_generation_time_sums_rounds_and_excludes_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = time.monotonic() + 1
    monkeypatch.setattr(_ai_streaming, "time", SimpleNamespace(monotonic=lambda: now))
    events = []

    class Clocked(MockAIProvider):
        async def _scripted_events(self, context: AIContext) -> AsyncIterator[StreamEvent]:
            nonlocal now
            now += 0.125
            async for event in super()._scripted_events(context):
                yield event

    async def read(name: str, args: dict[str, Any]) -> str:
        nonlocal now
        now += 3
        return "ok"

    async def report(event: AIResponseEvent) -> None:
        events.append(event)

    provider = Clocked(streaming=True, ai_responses=_calls(("read", {})))
    ch = AIChannel("ai1", provider=provider, tool_handler=read)
    ch._after_response_hook = report
    await _turn(ch, _tools("read"))
    assert events[0].generation_ms == 250
    assert events[0].latency_ms >= 3250
    assert AIResponseEvent("external", "done").generation_ms is None


async def test_warning_skips_json_and_keeps_the_whole_batch_in_order(streaming: bool) -> None:
    async def read(name: str, args: dict[str, Any]) -> Any:
        if name == "status":
            return {"state": "idle"}
        return "waiting"

    rounds = [_calls(("read", {}), ("status", {}))[0] for _ in range(3)]
    provider = MockAIProvider(
        streaming=streaming, ai_responses=[*rounds, AIResponse(content="done")]
    )
    ch = AIChannel(
        "ai1",
        provider=provider,
        tool_handler=read,
        tool_repeat_policy=ToolRepeatPolicy.CONSECUTIVE_ROUNDS,
    )
    run = await _turn(ch, _tools("read", "status"))
    batch = provider.calls[-1].messages[-1].content
    assert "last three" in batch[0].result
    assert batch[1].result == '{"state": "idle"}'
    assert run.calls[-2].result == "waiting"


async def test_another_call_making_progress_breaks_the_streak(streaming: bool) -> None:
    count = 0

    async def read(name: str, args: dict[str, Any]) -> str:
        nonlocal count
        if name == "progress":
            count += 1
            return str(count)
        return "waiting"

    rounds = [_calls(("progress", {}), ("read", {}))[0] for _ in range(10)]
    provider = MockAIProvider(
        streaming=streaming, ai_responses=[*rounds, AIResponse(content="done")]
    )
    ch = AIChannel(
        "ai1",
        provider=provider,
        tool_handler=read,
        tool_repeat_policy=ToolRepeatPolicy.CONSECUTIVE_ROUNDS,
    )
    run = await _turn(ch, _tools("read", "progress"))
    assert run.reason == "completed"
    assert len(run.calls) == 20
    assert all(
        m.content[1].result == "waiting" for m in provider.calls[-1].messages if m.role == "tool"
    )
