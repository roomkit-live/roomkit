"""What holds the kit's close for a delegation it finds inside one of the
calls that set its task up (RFC §23.3, §12.10.4).

Each of those calls (the creation of the task's child room, its agent's
attach, each shared channel's) runs under the delegation's hold, which the
close counts among the work it gives its grace, from the call's start. Once
the close began during a call, the hold outlasts the call's end until the
task's end has started, as the kit's own work: the task, announced, ends
cancelled. Whatever else the close waits for ends meanwhile, the delegation
stays held; neither its end's ``on_complete`` nor the caller's own work past
the delegation's return is. The hold is no work of its own: the close counts
it in its grace alone, so that it waits for the delegation no longer than
that grace, and its cut has nothing of it to cut. A close called from the
delegation's own calls does not wait for it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any


class CloseHolds:
    """The kit's holds of its delegations, each with the task it was taken
    in: what the close's grace waits for besides the kit's running work."""

    def __init__(self) -> None:
        self._held: dict[asyncio.Future[None], asyncio.Task[Any] | None] = {}

    def take(self) -> asyncio.Future[None]:
        """A hold for the delegation the current task runs, until released."""
        hold: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._held[hold] = asyncio.current_task()
        return hold

    def release(self, hold: asyncio.Future[None]) -> None:
        """Let *hold* go: the close no longer waits for it."""
        self._held.pop(hold, None)
        if not hold.done():
            hold.set_result(None)

    def waited(self, spared: set[asyncio.Task[Any]]) -> set[asyncio.Future[None]]:
        """The holds the close waits for: every one but those of the
        delegations run by the work the close is called from (*spared*)."""
        return {hold for hold, task in self._held.items() if task not in spared}


class CloseHold:
    """One delegation's hold: taken at the start of a call that sets its
    task up, unless the close began already; let go after the call unless
    the close began meanwhile, else once the task's end has started
    (:meth:`release`)."""

    def __init__(self, holds: CloseHolds, closing: Callable[[], bool]) -> None:
        self._holds = holds
        self._closing = closing
        self._hold: asyncio.Future[None] | None = None

    @contextmanager
    def call(self) -> Generator[None]:
        """Around one of the calls that set the delegation's task up."""
        if self._hold is None and not self._closing():
            self._hold = self._holds.take()
        try:
            yield
        finally:
            if not self._closing():
                self.release()

    def release(self) -> None:
        """The task's end has started, or the delegation returns: the close
        no longer holds it."""
        if self._hold is not None:
            self._holds.release(self._hold)
            self._hold = None
