"""Verify scenario ordering and deadlines with slow reads."""

from __future__ import annotations

import asyncio
import json
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from roomkit_providers.store import SQLiteStore

from roomkit.channels._mark_copies import compile_mark_patterns
from roomkit.models.framework_event import FrameworkEvent
from roomkit.models.room import Room
from tests.conformance._harness import Harness

_SCENARIOS = Path(__file__).parent / "scenarios/orchestration"

WORKER_BOUNDS = [
    "a-delegation-its-call-bound-cuts-posts-the-worker-cancelled",
    "a-team-call-its-bound-cuts-posts-each-worker-cancelled",
    "a-worker-past-its-task-timeout-is-cut-and-read-as-timed-out",
]


@pytest.mark.parametrize("store", ["memory", "sqlite"])
async def test_an_adopted_stream_keeps_its_target_during_a_slow_read(
    store: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first stream still belongs to the handle the scenario cancels."""
    name = "an-adopted-call-s-handle-cuts-its-turn-while-a-target-reads"
    path = _SCENARIOS.parent / "delivery" / f"{name}.json"
    scenario = json.loads(await asyncio.to_thread(path.read_text, encoding="utf-8"))
    factory = partial(SQLiteStore, tmp_path / "store.db") if store == "sqlite" else None
    harness = Harness(scenario, store_factory=factory)
    read = harness.kit._stream_context
    delayed = False

    async def slow_read(room_id: str, stream: Any) -> Any:
        nonlocal delayed
        if stream.trigger_event.content.body == "side":
            delayed = True
            await asyncio.sleep(0.05)
        return await read(room_id, stream)

    monkeypatch.setattr(harness.kit, "_stream_context", slow_read)
    problems = await harness.run()
    assert delayed
    assert not problems, "\n".join(problems)


@pytest.mark.wallclock
@pytest.mark.parametrize("store", ["memory", "sqlite"])
async def test_nested_deadlines_leave_room_for_post_timeout_reads(
    store: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The echo can still commit after the outer call releases its ticket."""
    name = "a-hook-waiting-on-an-adopted-call-whose-answer-sends-into-the-room-ends-at-the-timeout"
    path = _SCENARIOS.parent / "delivery" / f"{name}.json"
    scenario = json.loads(await asyncio.to_thread(path.read_text, encoding="utf-8"))
    factory = partial(SQLiteStore, tmp_path / "store.db") if store == "sqlite" else None
    harness = Harness(scenario, store_factory=factory)
    outer_ended = asyncio.Event()
    delayed = False
    get_room = harness.kit.store.get_room

    @harness.kit.on("process_timeout")
    async def timed_out(_event: FrameworkEvent) -> None:
        outer_ended.set()

    async def slow_read(room_id: str) -> Room:
        nonlocal delayed
        if outer_ended.is_set() and not delayed:
            delayed = True
            await asyncio.sleep(0.25)
        return await get_room(room_id)

    monkeypatch.setattr(harness.kit.store, "get_room", slow_read)
    problems = await harness.run()
    assert delayed
    assert not problems, "\n".join(problems)


def delay_child_preparation(harness: Harness, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Delay a real delegation's room creation while its call budget is running."""
    create = harness.kit.create_room
    prepared: list[str] = []

    async def delayed(**kwargs: Any) -> Room:
        if worker := kwargs.get("metadata", {}).get("task_agent_id"):
            prepared.append(worker)
            await asyncio.sleep(0.25)
        return await create(**kwargs)

    monkeypatch.setattr(harness.kit, "create_room", delayed)
    return prepared


@pytest.mark.wallclock
@pytest.mark.parametrize("store", ["memory", "sqlite"])
@pytest.mark.parametrize("scenario_name", WORKER_BOUNDS)
async def test_a_worker_timeout_leaves_room_for_preparation(
    store: str, tmp_path: Path, scenario_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The full contract includes reaching the worker, before its deadline cuts it."""
    path = _SCENARIOS / f"{scenario_name}.json"
    scenario = json.loads(await asyncio.to_thread(path.read_text, encoding="utf-8"))
    await compile_mark_patterns()
    factory = partial(SQLiteStore, tmp_path / "store.db") if store == "sqlite" else None
    reader = factory() if factory else None
    harness = Harness(scenario, store_factory=factory, observation_store=reader)
    prepared = delay_child_preparation(harness, monkeypatch)
    try:
        problems = await harness.run()
        assert len(prepared) == 1
        assert not problems, "\n".join(problems)
    finally:
        if reader is not None:
            await reader.close()


@pytest.mark.wallclock
@pytest.mark.parametrize("store", ["memory", "sqlite"])
@pytest.mark.parametrize(
    ("scenario_name", "channel_id", "round_index"),
    [
        (
            "a-team-worker-past-its-task-timeout-is-read-as-timed-out-beside-the-others",
            "critic",
            0,
        ),
        ("a-supervised-step-past-its-task-timeout-stops-the-chain-unreviewed", "sup", 1),
    ],
    ids=["parallel-worker", "supervisor-dispatch"],
)
async def test_a_team_timeout_leaves_room_for_a_slow_successful_turn(
    store: str, tmp_path: Path, scenario_name: str, channel_id: str, round_index: int
) -> None:
    """RMK-1331: a 250 ms pause must not time out the successful sibling or
    the supervisor's task-framing turn. Run the shared scenario's full assertions unchanged.

    This delay deliberately reproduces CI latency; it does not order workers.
    The analyst remains held forever, so its real timeout still has to fire.
    """
    path = _SCENARIOS / f"{scenario_name}.json"
    scenario = json.loads(await asyncio.to_thread(path.read_text, encoding="utf-8"))
    slow = next(
        channel for channel in scenario["setup"]["channels"] if channel["id"] == channel_id
    )
    slow["model"]["rounds"][round_index]["gate"] = "slow-successful-turn"
    await compile_mark_patterns()
    factory = partial(SQLiteStore, tmp_path / "store.db") if store == "sqlite" else None
    reader = factory() if factory else None
    harness = Harness(scenario, store_factory=factory, observation_store=reader)
    run = asyncio.create_task(harness.run())
    try:
        await harness.gates.wait_for("slow-successful-turn")
        await asyncio.sleep(0.25)
        harness.gates.open("slow-successful-turn")
        problems = await run
        assert not problems, "\n".join(problems)
    finally:
        if not run.done():
            run.cancel()
        await asyncio.gather(run, return_exceptions=True)
        if reader is not None:
            await reader.close()
