"""A live session shares the agent's local tool policy (RFC §6.4, §12.4)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from roomkit import Agent, HookExecution, HookTrigger
from roomkit.models.steering import Cancel
from roomkit.providers.ai import AIImagePart, MockAIProvider
from roomkit.tools import ExclusiveToolGroup
from roomkit.voice.realtime.reasoning import AgentReasoningBackend
from tests.test_realtime_reasoning import _channel as _delegating_channel
from tests.test_realtime_tool_calls import _channel, _Gated, until
from tests.test_tool_concurrency import _tools
from tests.test_tool_policy_exemptions import _calls


async def test_invalidation_is_local_to_overlapping_reads_in_one_session() -> None:
    handler = _Gated()
    kit, channel, provider, first, reports = await _channel(
        handler, tool_invalidation={"lookup": {"slow"}}
    )
    try:
        second = await channel.start_session("r1", "u2", "other")
        for session in first, second:
            await provider.simulate_tool_call(session, "read", "slow", {})
        await until(lambda: handler.started == 2)
        await provider.simulate_tool_call(first, "write", "lookup", {})
        await until(lambda: len(provider.tool_results) == 1)
        handler.release.set()
        await until(lambda: len(provider.tool_results) == len(reports) == 3)
        results = {(sid, key): value for sid, key, value in provider.tool_results}
        assert results[first.id, "read"].startswith("[stale_tool_result]")
        assert results[second.id, "read"] == "slow done"
        assert [r.result for r in reports if r.name == "slow"] == ["slow done", "slow done"]
        await provider.simulate_tool_call(first, "read", "slow", {})
        await until(lambda: len(provider.tool_results) == 4)
        assert provider.tool_results[-1][2] == "slow done"
    finally:
        handler.release.set()
        await kit.close()


@pytest.mark.parametrize("mode", ["sequential", "exclusive"])
async def test_a_waiter_can_be_cancelled_before_the_gate(mode: str) -> None:
    handler = _Gated()
    group = ExclusiveToolGroup()
    policy = {"lookup": "sequential"} if mode == "sequential" else dict(slow=group, lookup=group)
    kit, _, provider, session, reports = await _channel(handler, tool_concurrency=policy)
    try:
        await provider.simulate_tool_call(session, "reading", "slow", {})
        await until(lambda: handler.started == 1)
        await provider.simulate_tool_call(session, "queued", "lookup", {})
        await asyncio.sleep(0)
        assert handler.started == 1
        await provider.simulate_tool_call_cancellation(session, ["queued"])
        await until(lambda: len(reports) == 1)
        assert reports[0].cancelled and reports[0].tool_call_id == "queued"
        handler.release.set()
        await until(lambda: len(provider.tool_results) == 1)
        await provider.simulate_tool_call(session, "queued", "lookup", {})
        await until(lambda: len(provider.tool_results) == 2)
        assert handler.started == 2
        assert [row[1] for row in provider.tool_results] == ["reading", "queued"]
    finally:
        handler.release.set()
        await kit.close()


async def test_failed_writer_leaves_a_pending_read_alone() -> None:
    handler = _Gated()

    async def failing(name: str, args: dict[str, Any]) -> str:
        if name == "lookup":
            raise ValueError("write failed")
        return await handler(name, args)

    kit, _, provider, session, _ = await _channel(failing, tool_invalidation={"lookup": {"slow"}})
    try:
        await provider.simulate_tool_call(session, "reading", "slow", {})
        await until(lambda: handler.started == 1)
        await provider.simulate_tool_call(session, "write", "lookup", {})
        await until(lambda: len(provider.tool_results) == 1)
        handler.release.set()
        await until(lambda: len(provider.tool_results) == 2)
        assert provider.tool_results[-1][2] == "slow done"
    finally:
        handler.release.set()
        await kit.close()


async def test_a_stale_screenshot_stays_in_the_hook_only() -> None:
    started, release = asyncio.Event(), asyncio.Event()
    image = AIImagePart(url="data:image/png;base64,AAAA")

    async def capture(name: str, args: dict[str, Any]) -> Any:
        if name == "slow":
            started.set()
            await release.wait()
            return [image]
        return "ack"

    kit, _, provider, session, reports = await _channel(
        capture, tool_result_images=True, tool_invalidation={"lookup": {"slow"}}
    )
    try:
        await provider.simulate_tool_call(session, "read", "slow", {})
        await asyncio.wait_for(started.wait(), 3)
        await provider.simulate_tool_call(session, "write", "lookup", {})
        await until(lambda: bool(provider.tool_results))
        release.set()
        await until(lambda: len(provider.tool_results) == len(reports) == 2)
        assert provider.tool_parts == []
        assert provider.tool_results[-1][2].startswith("[stale_tool_result]")
        assert next(r.result for r in reports if r.name == "slow") == [image]
    finally:
        release.set()
        await kit.close()


async def test_a_writer_recovered_from_speech_invalidates_an_inflight_capture() -> None:
    handler = _Gated()
    kit, _, provider, session, reports = await _channel(
        handler, tool_invalidation={"lookup": {"slow"}}
    )
    try:
        await provider.simulate_tool_call(session, "capture", "slow", {})
        await until(lambda: handler.started == 1)
        await provider.simulate_transcription(session, "call:lookup{}", "assistant")
        await until(lambda: bool(provider.injected_texts))
        handler.release.set()
        await until(lambda: bool(provider.tool_results) and len(reports) == 2)
        assert len(provider.tool_results) == 1
        assert provider.tool_results[0][2].startswith("[stale_tool_result]")
        assert next(r.result for r in reports if r.name == "slow") == "slow done"
    finally:
        handler.release.set()
        await kit.close()


@pytest.mark.parametrize("ahead", ["its own round", "the session"])
async def test_an_agents_group_never_blocks_the_calls_queued_ahead_of_it(ahead: str) -> None:
    """The agent's second ``type`` is queued behind a call that needs the
    group too: holding it while queued would stop both for good."""
    desktop = ExclusiveToolGroup()
    ran: list[str] = []
    typing, release = asyncio.Event(), asyncio.Event()

    async def handler(name: str, arguments: dict[str, Any]) -> str:
        typing.set()
        await release.wait()
        ran.append(name)
        return "ok"

    own = ahead == "its own round"
    asked = ["type", "click", "type"] if own else ["type", "type"]
    agent = Agent(
        "reasoner",
        provider=MockAIProvider(ai_responses=_calls(*[(name, {}) for name in asked])),
        tool_concurrency={"type": desktop},
    )
    kit, _, provider, session = await _delegating_channel(
        AgentReasoningBackend(agent),
        tools=_tools("type", "click", "save"),
        tool_handler=handler,
        tool_concurrency={"click": desktop, "type" if own else "save": "sequential"},
        timeout=5.0,
    )
    try:
        await provider.simulate_transcription(session, "Go", "user", False)
        await provider.simulate_delegation(session, "d1", "integrator")
        await asyncio.wait_for(typing.wait(), 2)
        if not own:
            await provider.simulate_tool_call(session, "v1", "click", {})
            await provider.simulate_tool_call(session, "v2", "save", {})
        release.set()
        expected = sorted(asked if own else [*asked, "click", "save"])
        await until(lambda: sorted(ran) == expected and not desktop._lock.locked())
    finally:
        release.set()
        await kit.close()


@pytest.mark.parametrize("held_by", ["its group", "the session's order"])
async def test_a_cancel_stops_a_relayed_call_still_held_back(held_by: str) -> None:
    """The call waits in the session's queue, for the agent's group or for the
    call ahead of it: the Cancel of the agent's turn reaches it there."""
    desktop = ExclusiveToolGroup()
    ran: list[str] = []
    reports: list[tuple[str, bool]] = []
    ahead, release = asyncio.Event(), asyncio.Event()

    async def handler(name: str, arguments: dict[str, Any]) -> str:
        ahead.set()
        await release.wait()
        ran.append(name)
        return "ok"

    in_group = held_by == "its group"
    agent = Agent(
        "reasoner",
        provider=MockAIProvider(ai_responses=_calls(("click", {}))),
        tool_concurrency={"click": desktop} if in_group else {},
    )
    kit, _, provider, session = await _delegating_channel(
        AgentReasoningBackend(agent),
        tools=_tools("click", "save"),
        tool_handler=handler,
        tool_concurrency={"save" if in_group else "click": "sequential"},
        timeout=60.0,  # the Cancel ends the turn, not the delegation's own bound
    )

    @kit.hook(HookTrigger.ON_TOOL_CALL, execution=HookExecution.ASYNC)
    async def observe(event: Any, context: Any) -> None:
        reports.append((event.name, event.cancelled))

    try:
        await desktop._lock.acquire()
        if not in_group:
            await provider.simulate_tool_call(session, "v1", "save", {})
            await asyncio.wait_for(ahead.wait(), 2)
        await provider.simulate_transcription(session, "Go", "user", False)
        await provider.simulate_delegation(session, "d1", "integrator")
        await until(lambda: any(loop.held_waits for loop in agent._active_loops.values()))
        assert agent.steer(Cancel(reason="stop"), room_id="r1") == 1
        await until(lambda: not agent._active_loops)
        desktop._lock.release()
        release.set()
        expected = [("click", True)] if in_group else [("click", True), ("save", False)]
        await until(lambda: sorted(reports) == expected)
        assert "click" not in ran
        assert not desktop._lock.locked()
    finally:
        release.set()
        await kit.close()


async def test_calls_of_an_agents_group_run_in_the_order_it_asked() -> None:
    """``type`` also waits for the session's own group: ``click`` shares only
    the agent's, and stays behind it."""
    desktop, keyboard = ExclusiveToolGroup(), ExclusiveToolGroup()
    ran: list[str] = []
    dictating, release = asyncio.Event(), asyncio.Event()

    async def handler(name: str, arguments: dict[str, Any]) -> str:
        if name == "dictate":
            dictating.set()
            await release.wait()
        ran.append(name)
        return "ok"

    agent = Agent(
        "reasoner",
        provider=MockAIProvider(ai_responses=_calls(("type", {}), ("click", {}))),
        tool_concurrency={"type": desktop, "click": desktop},
    )
    kit, _, provider, session = await _delegating_channel(
        AgentReasoningBackend(agent),
        tools=_tools("type", "click", "dictate"),
        tool_handler=handler,
        tool_concurrency={"type": keyboard, "dictate": keyboard},
        timeout=5.0,
    )
    try:
        await provider.simulate_transcription(session, "Go", "user", False)
        await provider.simulate_tool_call(session, "v1", "dictate", {})
        await asyncio.wait_for(dictating.wait(), 2)
        await provider.simulate_delegation(session, "d1", "integrator")
        await until(
            lambda: any(len(loop.held_waits) == 2 for loop in agent._active_loops.values())
        )
        release.set()
        await until(lambda: len(ran) == 3)
        assert ran == ["dictate", "type", "click"]
    finally:
        release.set()
        await kit.close()


@pytest.mark.parametrize("policy", [{}, {"save": "sequential"}], ids=["no policy", "a policy"])
async def test_a_cancel_leaves_the_session_a_relayed_call_opened_alone(policy: Any) -> None:
    """The handler dials another session: its calls are not the turn's."""
    ran: list[str] = []
    dialled, spoken = asyncio.Event(), asyncio.Event()

    async def book(name: str, arguments: dict[str, Any]) -> str:
        ran.append(name)
        return "ok"

    customer, _, line, called = await _delegating_channel(
        None, tools=_tools("book"), tool_handler=book, tool_concurrency={"book": "sequential"}
    )

    async def receive() -> None:
        await spoken.wait()
        await line.simulate_tool_call(called, "c1", "book", {})

    receiving: list[asyncio.Task[None]] = []

    async def dial(name: str, arguments: dict[str, Any]) -> str:
        receiving.append(asyncio.create_task(receive()))
        dialled.set()
        return "dialled"

    agent = Agent("reasoner", provider=MockAIProvider(ai_responses=_calls(("dial", {}))))
    kit, _, provider, session = await _delegating_channel(
        AgentReasoningBackend(agent),
        tools=_tools("dial", "save"),
        tool_handler=dial,
        tool_concurrency=policy,
    )
    try:
        await provider.simulate_transcription(session, "Go", "user", False)
        await provider.simulate_delegation(session, "d1", "integrator")
        await asyncio.wait_for(dialled.wait(), 2)
        assert agent.steer(Cancel(reason="stop"), room_id="r1") == 1
        spoken.set()
        await receiving[0]
        await until(lambda: line.tool_results)
        assert ran == ["book"]
    finally:
        await kit.close()
        await customer.close()
