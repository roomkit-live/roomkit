"""Policy shared by model rounds and live tool calls (RFC §6.4, §12.4)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, Callable, Collection, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext
from contextvars import ContextVar
from typing import Any

from roomkit.tools.concurrency import ExclusiveToolGroup, ToolConcurrency, tool_concurrency_policy

logger = logging.getLogger("roomkit.tools")

CHANGED_INTO_BARRIER = (
    "This call was not run: its arguments were changed before it ran, and the changed call must "
    "run in sequence, which the arguments you sent did not ask for. Repeating it the same way "
    "will be refused again."
)
STALE_TOOL_RESULT = (
    "[stale_tool_result] State changed. Read again before relying on this observation."
)


def invalidation_policy(
    mapping: Mapping[str, Collection[str]] | None,
) -> dict[str, frozenset[str]]:
    """Freeze the host configuration. Empty target sets have no effect."""
    policy = {}
    for writer, reads in (mapping or {}).items():
        if (
            not isinstance(writer, str)
            or not writer
            or isinstance(reads, (str, bytes))
            or not isinstance(reads, Collection)
            or any(not isinstance(name, str) or not name for name in reads)
        ):
            raise ValueError("tool_invalidation maps writer names to collections of read names")
        if reads:
            policy[writer] = frozenset(reads)
    return policy


def ordered_after(reader: int, writer: int, modes: list[ToolConcurrency | None]) -> bool:
    """Only the scheduler can establish order within a batch."""
    if reader <= writer:
        return False
    mode = modes[writer]
    if isinstance(mode, ExclusiveToolGroup) and modes[reader] is mode:
        return True
    return "sequential" in modes[writer : reader + 1]


# Set by the voice relay. Read only when preparing a delegated agent turn.
session_schedule: ContextVar[ToolSchedule | None] = ContextVar("session_schedule", default=None)


class ToolSchedule:
    """Channel-owned policy. A shared exclusive group keeps its identity."""

    def __init__(
        self,
        concurrency: Mapping[str, ToolConcurrency] | None = None,
        invalidation: Mapping[str, Collection[str]] | None = None,
        early: Collection[str] | None = None,
        barriers: Mapping[str, Callable[[dict[str, Any]], bool]] | None = None,
    ) -> None:
        self.concurrency = tool_concurrency_policy(concurrency)
        self.invalidation = invalidation_policy(invalidation)
        if isinstance(early, (str, bytes)) or any(
            not isinstance(name, str) or not name for name in early or ()
        ):
            raise ValueError("early_tools must be a collection of non-empty tool names")
        self.early = frozenset(early or ())
        self.barriers = dict(barriers or {})
        for name, predicate in self.barriers.items():
            if not isinstance(name, str) or not name or not callable(predicate):
                raise ValueError("tool_barriers maps tool names to predicates")
        self._session_groups: set[str] = set()

    def for_delegation(self) -> ToolSchedule:
        """Inherit the session policy for this round without taking its locks twice."""
        session = session_schedule.get()
        if session is None:
            return self
        modes = dict(self.concurrency)
        targets = dict(self.invalidation)
        for name, mode in session.concurrency.items():
            if modes.get(name, "parallel") == "parallel":
                modes[name] = mode
        for writer, reads in session.invalidation.items():
            targets[writer] = targets.get(writer, frozenset()) | reads
        merged = ToolSchedule(modes, targets, self.early, self.barriers)
        # The voice gate owns admission in session order. The outer round
        # still needs to know the group for scheduling and replay.
        merged._session_groups = {
            name
            for name, mode in session.concurrency.items()
            if isinstance(mode, ExclusiveToolGroup) and modes.get(name) is mode
        }
        return merged

    def barrier_for(self, name: str, arguments: dict[str, Any]) -> bool:
        """Whether the call runs alone. A predicate reads the model's arguments
        before any schema does: one that raises keeps the safe order."""
        if self.concurrency.get(name) == "sequential":
            return True
        predicate = self.barriers.get(name)
        if predicate is None:
            return False
        try:
            return bool(predicate(arguments))
        except Exception:
            logger.warning("tool_barriers failed for %s, which runs alone", name, exc_info=True)
            return True

    def can_start_early(self, name: str) -> bool:
        return (
            name in self.early
            and name not in self.barriers
            and name not in self.invalidation
            and self.concurrency.get(name, "parallel") == "parallel"
        )

    def lock_for(self, name: str) -> asyncio.Lock | None:
        """What the round takes before the gate, outside the handler timeout."""
        mode = self.concurrency.get(name)
        if isinstance(mode, ExclusiveToolGroup) and name not in self._session_groups:
            return mode._lock
        return None

    def admission(self, name: str) -> AbstractAsyncContextManager[object]:
        """Acquire the resource before the gate, outside the handler timeout."""
        mode = self.concurrency.get(name)
        if isinstance(mode, ExclusiveToolGroup) and name not in self._session_groups:
            return mode._lock
        return nullcontext()


class LiveCalls:
    """Admission order and active observations for one live session (§12.4).

    Reserve before spawning. An executor may be cancelled before its first
    poll, so its owner also releases the reservation when closing the call.
    Only outstanding calls are retained, without payloads or model ids.
    """

    def __init__(self, schedule: ToolSchedule) -> None:
        self.schedule = schedule
        self.pending: dict[LiveCall, None] = {}

    def reserve(self, name: str) -> LiveCall:
        call = LiveCall(self, name, self.schedule.concurrency.get(name))
        self.pending[call] = None
        return call


class LiveCall:
    def __init__(self, calls: LiveCalls, name: str, mode: ToolConcurrency | None) -> None:
        self.calls = calls
        self.name = name
        self.mode = mode
        self.done = asyncio.Event()
        self.active = self.stale = False

    @asynccontextmanager
    async def admission(self) -> AsyncGenerator[None]:
        try:
            for earlier in tuple(self.calls.pending):
                if earlier is self:
                    break
                if (
                    self.mode == "sequential"
                    or earlier.mode == "sequential"
                    or isinstance(self.mode, ExclusiveToolGroup)
                    and self.mode is earlier.mode
                ):
                    await earlier.done.wait()
            async with self.calls.schedule.admission(self.name):
                self.active = True
                yield
        finally:
            self.close()

    def served(self) -> bool:
        """Commit a successful verdict. Only overlapping reads can be stale."""
        targets = self.calls.schedule.invalidation.get(self.name)
        if targets:
            for read in self.calls.pending:
                if read is not self and read.active and read.name in targets:
                    read.stale = True
        return self.stale

    def close(self) -> None:
        self.calls.pending.pop(self, None)
        self.done.set()
