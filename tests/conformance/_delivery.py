"""The kit's delivery backend a scenario's ``setup.kit`` names (RFC §22.2),
its reads, and the calls waiting for a room's lock.

roomkit-specs ``conformance/README.md`` ("Setup"): the in-memory backend,
started with the kit; the runner's idle wait waits for its queue, the items
waiting out a retry and those its worker holds, until a ``close`` call
closes the kit. ("Calls"): ``delivery_backend.get_queue_depth`` and
``delivery_backend.dequeue`` read it, once the kit closed too. ("Steps"):
the ``wait_for_lock`` step waits until calls wait for a room's lock.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from roomkit import DeliveryItem, RoomKit
from roomkit.delivery.memory import InMemoryDeliveryBackend
from tests.conformance._calls import Call, UnreadableError, read

if TYPE_CHECKING:
    from tests.conformance._harness import Harness

_BOUNDS = {
    "retry_delay_ms": "retry_delay",
    "max_retry_delay_ms": "max_retry_delay",
}
_SIZES = ("max_queue_size", "max_dead_letter_size")
_LOCK_BOUND_S = 5.0
_WORKER_ID = "conformance-reader"


class _RedeliveringBackend(InMemoryDeliveryBackend):
    """The in-memory backend, delivering each item once more after its worker
    acknowledged it, as an at-least-once queue may (README, Setup
    ``delivery_backend.redelivers_acknowledged``; RFC §22.1)."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # Each item a worker took, by its id, until it is acknowledged.
        self._taken: dict[str, DeliveryItem] = {}
        self._redelivered: set[str] = set()

    async def dequeue(
        self, worker_id: str, batch_size: int = 1, timeout: float = 5.0
    ) -> list[DeliveryItem]:
        items = await super().dequeue(worker_id, batch_size=batch_size, timeout=timeout)
        self._taken.update((item.id, item) for item in items)
        return items

    async def ack(self, item_id: str) -> None:
        await super().ack(item_id)
        item = self._taken.pop(item_id, None)
        if item is None or item_id in self._redelivered:
            return
        self._redelivered.add(item_id)
        # The item as the queue holds it: what its worker made of it is not kept.
        update = {"outcome": None, "worker_id": None, "error": None}
        await self.enqueue(item.model_copy(deep=True, update=update))


def delivery_options(kit: Mapping[str, Any]) -> dict[str, Any]:
    """The kit's ``delivery_backend`` keyword a scenario's ``setup.kit`` names."""
    if "delivery_backend" not in kit:
        return {}
    spec = kit["delivery_backend"]
    kwargs: dict[str, Any] = {key: spec[key] for key in _SIZES if key in spec}
    kwargs |= {name: spec[key] / 1000 for key, name in _BOUNDS.items() if key in spec}
    backend = (
        _RedeliveringBackend if spec.get("redelivers_acknowledged") else InMemoryDeliveryBackend
    )
    return {"delivery_backend": read(lambda: backend(**kwargs))}


async def start_backend(kit: RoomKit) -> None:
    """Starts the kit's delivery backend, as entering the kit does."""
    backend = kit.delivery_backend
    if backend is not None:
        await backend.start(kit)


async def backend_busy(kit: RoomKit) -> bool:
    """Whether the kit's in-memory backend still holds work: a queued item,
    one waiting out its retry delay, or one its worker claimed."""
    backend = kit.delivery_backend
    if not isinstance(backend, InMemoryDeliveryBackend):
        return False
    return bool(await backend.get_queue_depth() or backend._in_flight)


def lock_waiters(kit: RoomKit, room_id: str) -> int:
    """How many calls wait for *room_id*'s lock, read off the kit's
    in-memory lock manager's ``asyncio.Lock``: the core offers no public
    count."""
    lock = kit._given_lock_manager._locks.get(room_id)  # type: ignore[attr-defined]
    waiters = getattr(lock, "_waiters", None) or ()
    return sum(1 for waiter in waiters if not waiter.cancelled())


async def wait_for_lock(kit: RoomKit, room_id: str, waiters: int) -> None:
    """Waits until *waiters* calls wait for *room_id*'s lock.

    Raises:
        TimeoutError: fewer wait after five seconds.
    """
    async with asyncio.timeout(_LOCK_BOUND_S):
        while lock_waiters(kit, room_id) < waiters:
            await asyncio.sleep(0.001)


def _backend(kit: RoomKit) -> InMemoryDeliveryBackend:
    backend = kit.delivery_backend
    if not isinstance(backend, InMemoryDeliveryBackend):
        raise UnreadableError("the kit holds no in-memory delivery backend (setup.kit)")
    return backend


async def _queue_depth(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> int:
    return await _backend(kit).get_queue_depth()


async def _dequeue(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> list[Any]:
    """The items a worker of the runner's own claims, each ``{id, room_id, content}``."""
    items = await _backend(kit).dequeue(
        _WORKER_ID,
        batch_size=spec.get("batch_size", 1),
        timeout=spec.get("timeout_ms", 5000) / 1000,
    )
    return [{"id": item.id, "room_id": item.room_id, "content": item.content} for item in items]


DELIVERY_CALLS: dict[str, Call] = {
    "delivery_backend.get_queue_depth": _queue_depth,
    "delivery_backend.dequeue": _dequeue,
}
DELIVERY_ARGUMENTS = {
    "delivery_backend.get_queue_depth": set(),
    "delivery_backend.dequeue": {"batch_size", "timeout_ms"},
}
