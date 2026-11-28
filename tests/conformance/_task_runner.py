"""The kit's task runner and a task's completion callback, scripted for a run
(roomkit-specs ``conformance/README.md``: "Setup" ``kit.task_runner``;
"Calls" ``delegate``'s ``on_complete`` and ``task_runner.close``; "Expectations"
``completions``).

A scripted task runner (RFC §23.1) refuses each task it is handed: its
``submit`` raises the runner's own failure, :class:`RunnerRefusedError`, and
takes nothing, so the delegation ends the task itself (RFC §23.3). A scripted
completion callback records the status of the result it was handed once it
returned, or once it was cut (the kit's close cutting it, RFC §12.10.4),
after holding at its gate.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from typing import TYPE_CHECKING, Any

from roomkit.tasks import TaskRunner
from roomkit.tasks.models import DelegatedTask, DelegatedTaskResult

if TYPE_CHECKING:
    from roomkit import RoomKit
    from tests.conformance._harness import Harness

Completion = Callable[[DelegatedTaskResult], Awaitable[None]]

TASK_RUNNER = {"refuses"}
ON_COMPLETE = {"name", "gate"}


class RunnerRefusedError(RuntimeError):
    """What the scripted runner's ``submit`` raises: the runner's own failure,
    ``task runner refused: <message>`` (README, Errors: ``runner_failed``)."""


class RefusingTaskRunner(TaskRunner):
    """A task runner whose every ``submit`` refuses its task, which it never
    takes, and so never ends (RFC §23.1)."""

    def __init__(self, message: str) -> None:
        self._message = message

    async def submit(
        self,
        kit: RoomKit,
        task: DelegatedTask,
        *,
        context: dict[str, Any] | None = None,
        on_complete: Completion | None = None,
    ) -> None:
        raise RunnerRefusedError(f"task runner refused: {self._message}")

    async def cancel(self, task_id: str) -> bool:
        return False

    async def close(self) -> None:
        return None


def task_runner_options(kit_setup: Mapping[str, Any]) -> dict[str, Any]:
    """The kit's ``task_runner`` argument when the setup scripts one."""
    if "task_runner" not in kit_setup:
        return {}
    return {"task_runner": RefusingTaskRunner(kit_setup["task_runner"]["refuses"])}


def completion_callback(harness: Harness, spec: Mapping[str, Any]) -> Completion:
    """A scripted completion callback (``delegate``'s ``on_complete``): it holds
    at its gate, then returns; each call is recorded under ``completions`` by
    its name once it returned, or once it was cut."""
    name, gate = spec["name"], spec.get("gate")

    async def on_complete(result: DelegatedTaskResult) -> None:
        status = str(result.status)
        try:
            if gate is not None:
                await harness.gates.hold(gate)
        except asyncio.CancelledError:
            harness.record_completion(name, {"status": status, "cut": True})
            raise
        harness.record_completion(name, {"status": status, "cut": False})

    return on_complete


async def close_task_runner(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> None:
    """``task_runner.close``: the kit's task runner's own close, the kit left open."""
    await kit.task_runner.close()
