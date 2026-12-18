"""Policy shared by model rounds and live tool calls (RFC §6.4, §12.4)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, Callable, Collection, Generator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from roomkit.tools.concurrency import ExclusiveToolGroup, ToolConcurrency, tool_concurrency_policy

if TYPE_CHECKING:
    from roomkit.tools.context import _ToolLoopContext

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


@dataclass(frozen=True, slots=True)
class _Relay:
    """What an agent's turn hands the session's queue with a call it relays."""

    turn: _ToolLoopContext
    """The turn whose Cancel ends the call's wait."""
    group: ExclusiveToolGroup | None
    """The exclusive group the agent's policy gives the call."""


# Taken by the session's queue when it books the call being relayed.
_relay: ContextVar[_Relay | None] = ContextVar("_relay", default=None)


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
        self._relayed: frozenset[str] = frozenset()

    def for_delegation(self, relayed: Collection[str]) -> ToolSchedule:
        """Inherit the session policy for this round. The *relayed* tools run
        through the session's queue, which takes their group in its own order:
        held here, it would block the calls the session put ahead of them."""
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
        merged._relayed = frozenset(relayed)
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

    def group_of(self, name: str) -> ExclusiveToolGroup | None:
        mode = self.concurrency.get(name)
        return mode if isinstance(mode, ExclusiveToolGroup) else None

    def lock_for(self, name: str) -> asyncio.Lock | None:
        """What the round takes before the gate, outside the handler timeout."""
        group = None if name in self._relayed else self.group_of(name)
        return group._lock if group is not None else None

    @contextmanager
    def relaying(self, name: str, turn: _ToolLoopContext) -> Generator[None]:
        """Hand *turn*'s call to the session's queue, with its group when the
        round does not hold it. A session without a policy has no queue to
        take it: the handler would pass it on to whatever it starts."""
        if session_schedule.get() is None:
            yield
            return
        group = self.group_of(name) if name in self._relayed else None
        token = _relay.set(_Relay(turn, group))
        try:
            yield
        finally:
            _relay.reset(token)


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
        relay = _relay.get()
        # This call's alone: what its handler starts inherits the context.
        _relay.set(None)
        call = LiveCall(self, name, self.schedule.concurrency.get(name), relay)
        self.pending[call] = None
        return call


class LiveCall:
    def __init__(
        self,
        calls: LiveCalls,
        name: str,
        mode: ToolConcurrency | None,
        relay: _Relay | None = None,
    ) -> None:
        self.calls = calls
        self.name = name
        self.mode = mode
        self.turn = relay.turn if relay is not None else None
        relayed = relay.group if relay is not None else None
        groups = {g for g in (calls.schedule.group_of(name), relayed) if g is not None}
        # One order everywhere, so two calls needing the same two never cross.
        self.groups = sorted(groups, key=id)
        self.done = asyncio.Event()
        self.active = self.stale = False

    @asynccontextmanager
    async def admission(self) -> AsyncGenerator[bool]:
        """Wait for the call's place, held while it runs. ``False`` when the
        turn that relayed it was cancelled first: it must not run (RFC §21.3)."""
        try:
            async with AsyncExitStack() as held:
                take = partial(self._take_place, held)
                if self.turn is None:
                    await take()
                    self.active = True
                else:
                    self.active = await self.turn.held_back(take)
                yield self.active
        finally:
            self.close()

    async def _take_place(self, held: AsyncExitStack[bool | None]) -> None:
        """Let the calls ahead finish, then enter the groups, kept by *held*.
        Nothing is held while waiting for a call ahead."""
        for earlier in tuple(self.calls.pending):
            if earlier is self:
                break
            if self._follows(earlier):
                await earlier.done.wait()
        for group in self.groups:
            await held.enter_async_context(group._lock)

    def _follows(self, earlier: LiveCall) -> bool:
        """Whether the call waits for one booked before it: calls that share a
        group enter it in order (RFC §6.4)."""
        if "sequential" in (self.mode, earlier.mode):
            return True
        return not set(self.groups).isdisjoint(earlier.groups)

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
