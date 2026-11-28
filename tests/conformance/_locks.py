"""The kit's lock manager and delivery gap a scenario's ``setup.kit`` names
(RFC §13.5).

roomkit-specs ``conformance/README.md`` ("Setup"): ``lock_manager``, the
in-memory lock manager whose release fails with ``release_error`` while a
``lock_releases`` step has set it failing, or, of kind ``recording``, a
manager of no in-memory kind that records the keys it holds, and
``delivery_gap_timeout_ms``, how long a delivery lane waits on a cursor hole
before it skips it. ("Steps"): ``{"lock_releases": "fail" | "succeed"}``.
("Calls"): ``locks.read``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from roomkit import InMemoryLockManager, RoomKit
from tests.conformance._calls import UnreadableError

if TYPE_CHECKING:
    from tests.conformance._calls import Call
    from tests.conformance._harness import Harness

# The framework event of a delivery lane's gap skip (§8.2, §13.5).
LOCK_EVENTS = ("delivery_skipped",)


class LockReleaseFailedError(Exception):
    """What a scripted lock manager's failing release raises."""


class ScriptedLockManager(InMemoryLockManager):
    """The in-memory lock manager, whose release fails while ``failing`` is
    set, as a distributed lock that finds its lease expired at release."""

    def __init__(self, release_error: str) -> None:
        super().__init__()
        self.release_error = release_error
        self.failing = False

    @asynccontextmanager
    async def locked(self, room_id: str) -> AsyncGenerator[None, None]:
        async with super().locked(room_id):
            yield
        if self.failing:
            raise LockReleaseFailedError(self.release_error)


# How the kit keys the locks of another kind than a room's in a manager of
# no in-memory kind: led by a NUL character, a delivery claim named for its
# room (RFC §13.5).
_OTHER_KIND = "\x00"
_DELIVERY_CLAIM = _OTHER_KIND + "__delivery__:"


class RecordingLockManager(InMemoryLockManager):
    """A lock manager of no in-memory kind over the in-memory locks, as one
    shared across processes is: having its own ``locked``, it is handed every
    kind of lock the kit takes, each key of another kind led by a NUL
    character, and it records the keys it holds (README, ``locks.read``)."""

    def __init__(self) -> None:
        super().__init__()
        self.held: Counter[str] = Counter()

    @asynccontextmanager
    async def locked(self, room_id: str) -> AsyncGenerator[None, None]:
        async with super().locked(room_id):
            self.held[room_id] += 1
            try:
                yield
            finally:
                self.held[room_id] -= 1
                if not self.held[room_id]:
                    del self.held[room_id]


def lock_options(kit: Mapping[str, Any]) -> dict[str, Any]:
    """The kit's ``lock_manager`` and ``delivery_gap_timeout`` keywords a
    scenario's ``setup.kit`` names."""
    kwargs: dict[str, Any] = {}
    kind = kit.get("lock_manager", {}).get("kind")
    if kind == "recording":
        kwargs["lock_manager"] = RecordingLockManager()
    elif kind == "memory" and "release_error" not in kit["lock_manager"]:
        kwargs["lock_manager"] = InMemoryLockManager()
    elif "lock_manager" in kit:
        kwargs["lock_manager"] = ScriptedLockManager(kit["lock_manager"]["release_error"])
    if "delivery_gap_timeout_ms" in kit:
        kwargs["delivery_gap_timeout"] = kit["delivery_gap_timeout_ms"] / 1000
    return kwargs


def set_lock_releases(kit: RoomKit, releases: str) -> None:
    """Sets the releases of the kit's scripted lock manager failing or
    succeeding, from the next one on.

    Raises:
        ValueError: the scenario's kit has no scripted lock manager.
    """
    manager = kit.lock_manager
    if not isinstance(manager, ScriptedLockManager):
        raise ValueError("a lock_releases step needs setup.kit.lock_manager")
    manager.failing = releases == "fail"


async def _read_locks(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    """What the kit's recording lock manager holds now (README, ``locks.read``)."""
    manager = kit.lock_manager
    if not isinstance(manager, RecordingLockManager):
        # The scenario's own mistake, never a refusal of the kit's.
        raise UnreadableError("locks.read needs setup.kit.lock_manager of kind recording")
    keys = list(manager.held)
    return {
        "room_locks": sorted(key for key in keys if not key.startswith(_OTHER_KIND)),
        "delivery_claims": sorted(
            key.removeprefix(_DELIVERY_CLAIM) for key in keys if key.startswith(_DELIVERY_CLAIM)
        ),
    }


LOCK_CALLS: dict[str, Call] = {"locks.read": _read_locks}
