"""Local tool concurrency in a model round (RFC §6.4)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from roomkit import Agent, AIChannel
from roomkit.models.steering import Cancel
from roomkit.providers.ai.mock import MockAIProvider
from roomkit.tools import ExclusiveToolGroup
from tests.test_tool_policy_exemptions import _calls, _turn


def _model(streaming: bool, *names: str) -> MockAIProvider:
    return MockAIProvider(
        ai_responses=_calls(*[(name, {}) for name in names]), streaming=streaming
    )


def _tools(*names: str) -> list[dict[str, Any]]:
    return [
        {"name": name, "description": name, "parameters": {"type": "object"}} for name in names
    ]


async def test_sequential_waits_on_both_sides_of_the_barrier(streaming: bool) -> None:
    names = ("left", "right", "save", "refresh", "last")
    entered = {name: asyncio.Event() for name in names}
    release = {name: asyncio.Event() for name in names}

    async def handler(name: str, arguments: dict[str, Any]) -> str:
        entered[name].set()
        await release[name].wait()
        return name

    agent = Agent(
        "ai1",
        provider=_model(streaming, *names),
        tool_handler=handler,
        tool_concurrency={"save": "sequential", "refresh": "sequential"},
    )
    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        turn = tasks.create_task(_turn(agent, _tools(*names)))
        await entered["left"].wait()
        await entered["right"].wait()
        assert not entered["save"].is_set()
        release["right"].set()
        release["left"].set()
        await entered["save"].wait()
        assert not entered["refresh"].is_set()
        release["save"].set()
        await entered["refresh"].wait()
        assert not entered["last"].is_set()
        release["refresh"].set()
        release["last"].set()
    assert [call.result for call in turn.result().calls] == list(names)


async def test_a_failed_call_releases_its_group_and_waiting_costs_no_timeout(
    streaming: bool,
) -> None:
    group = ExclusiveToolGroup()
    seen: list[str] = []

    async def handler(name: str, arguments: dict[str, Any]) -> str:
        seen.append(name)
        if name == "slow":
            await asyncio.sleep(0.06)
            seen.append("failed")
            raise ValueError("failure")
        return "ok"

    channel = AIChannel(
        "ai1",
        provider=_model(streaming, "slow", "fast"),
        tool_handler=handler,
        tool_concurrency={"slow": group, "fast": group},
        tool_timeouts={"fast": 0.02},
    )
    async with asyncio.timeout(5):
        result = await _turn(channel, _tools("slow", "fast"))
    assert seen == ["slow", "failed", "fast"]
    assert result.calls[0].failed
    assert result.calls[1].result == "ok"


async def test_shared_group_survives_cancelled_waiter_and_holder(streaming: bool) -> None:
    group = ExclusiveToolGroup()
    seen: list[str] = []
    started = asyncio.Event()
    waiting = asyncio.Event()

    async def handler(name: str, arguments: dict[str, Any]) -> str:
        seen.append(name)
        if name == "held":
            started.set()
            await asyncio.Event().wait()
        if name == "independent":
            waiting.set()
        return name

    async def run(name: str, *others: str) -> None:
        channel = AIChannel(
            "ai1",
            provider=_model(streaming, name, *others),
            tool_handler=handler,
            tool_concurrency={name: group},
        )
        await _turn(channel, _tools(name, *others))

    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        holder = tasks.create_task(run("held"))
        await started.wait()
        waiter = tasks.create_task(run("cancelled", "independent"))
        await waiting.wait()
        assert seen == ["held", "independent"]
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        holder.cancel()
        with pytest.raises(asyncio.CancelledError):
            await holder
        await run("next")
    assert seen == ["held", "independent", "next"]


def test_bad_policy_is_rejected_before_a_turn() -> None:
    with pytest.raises(ValueError, match="click"):
        AIChannel("ai1", provider=MockAIProvider(), tool_concurrency={"click": "typo"})


@pytest.mark.parametrize("mode", ["sequential", "exclusive"])
async def test_a_cancel_stops_the_calls_still_held_back(streaming: bool, mode: str) -> None:
    ran: list[str] = []
    clicked, release = asyncio.Event(), asyncio.Event()

    async def handler(name: str, arguments: dict[str, Any]) -> str:
        ran.append(name)
        clicked.set()
        await release.wait()
        return "ok"

    policy: Any = "sequential" if mode == "sequential" else ExclusiveToolGroup()
    channel = AIChannel(
        "ai1",
        provider=_model(streaming, "click", "pay"),
        tool_handler=handler,
        tool_concurrency={"click": policy, "pay": policy},
    )
    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        turn = tasks.create_task(_turn(channel, _tools("click", "pay")))
        await clicked.wait()
        assert channel.steer(Cancel(reason="stop"), room_id="r1") == 1
        release.set()
    run = turn.result()
    assert ran == ["click"]
    assert run.reason == "cancelled"
    assert [call.failed for call in run.calls] == [False, True]


async def test_a_cancel_ends_the_wait_for_a_group_another_channel_holds(streaming: bool) -> None:
    group = ExclusiveToolGroup()
    ran: list[str] = []
    looked = asyncio.Event()

    async def handler(name: str, arguments: dict[str, Any]) -> str:
        ran.append(name)
        looked.set()
        return "ok"

    channel = AIChannel(
        "ai1",
        provider=_model(streaming, "click", "look"),
        tool_handler=handler,
        tool_concurrency={"click": group},
    )
    async with asyncio.timeout(5), group._lock:
        turn = asyncio.create_task(_turn(channel, _tools("click", "look")))
        await looked.wait()
        assert channel.steer(Cancel(reason="stop"), room_id="r1") == 1
        run = await turn
    assert ran == ["look"] and run.reason == "cancelled"
    assert not group._lock.locked()


async def test_a_second_cancel_still_reaches_the_rooms_other_turns(streaming: bool) -> None:
    """The first is still cutting its turn's wait when the second comes."""
    group = ExclusiveToolGroup()
    asks = _calls(("click", {}))[0]
    channel = AIChannel(
        "ai1",
        provider=MockAIProvider(ai_responses=[asks, asks], streaming=streaming),
        tool_handler=_unreached,
        tool_concurrency={"click": group},
    )
    async with asyncio.timeout(5), group._lock:
        turns = [asyncio.create_task(_turn(channel, _tools("click"))) for _ in range(2)]
        while sum(len(loop.held_waits) for loop in channel._active_loops.values()) < 2:
            await asyncio.sleep(0)
        first = next(iter(channel._active_loops))
        channel.steer(Cancel(reason="stop"), loop_id=first)
        await asyncio.sleep(0)
        channel.steer(Cancel(reason="stop"), room_id="r1")
        runs = await asyncio.gather(*turns)
    assert [run.reason for run in runs] == ["cancelled", "cancelled"]


async def _unreached(name: str, arguments: dict[str, Any]) -> str:
    raise AssertionError(f"{name} ran")
