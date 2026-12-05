"""In-memory delivery backend.

Default backend using ``asyncio.Queue``.  Suitable for single-process
deployments — items are not persisted and are lost on crash.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from itertools import islice
from typing import TYPE_CHECKING
from uuid import uuid4

from roomkit.delivery.base import (
    DeliveryBackend,
    DeliveryItem,
    DeliveryItemStatus,
    check_retry_delays,
    retry_delay,
)
from roomkit.delivery.worker import run_worker_loop
from roomkit.store.base import refuse_negative

if TYPE_CHECKING:
    from roomkit.core.framework import RoomKit

logger = logging.getLogger("roomkit.delivery.memory")


class InMemoryDeliveryBackend(DeliveryBackend):
    """Asyncio-queue-based delivery backend (single process, no persistence).

    Items flow through ``_queue`` → ``_in_flight`` → acked/dead-lettered;
    a nacked item with retries left waits in ``_delayed`` before it is queued
    again. A background worker task drains the queue and executes deliveries.

    Args:
        max_queue_size: Bound on the queue.
        max_dead_letter_size: Bound on the dead-letter queue (oldest dropped).
        retry_delay: Seconds before the first retry; each next one waits
            twice as long, up to *max_retry_delay*. 0 retries at once.
        max_retry_delay: Cap on the wait before a retry.
    """

    def __init__(
        self,
        max_queue_size: int = 1000,
        max_dead_letter_size: int = 1000,
        *,
        retry_delay: float = 1.0,
        max_retry_delay: float = 60.0,
    ) -> None:
        check_retry_delays(retry_delay, max_retry_delay)
        self._retry_delay = retry_delay
        self._max_retry_delay = max_retry_delay
        self._delayed: dict[str, tuple[DeliveryItem, asyncio.TimerHandle]] = {}
        self._queue: asyncio.Queue[DeliveryItem] = asyncio.Queue(
            maxsize=max_queue_size,
        )
        self._in_flight: dict[str, DeliveryItem] = {}
        self._dead_letter: deque[DeliveryItem] = deque(
            maxlen=max_dead_letter_size,
        )
        self._worker_task: asyncio.Task[None] | None = None
        self._kit: RoomKit | None = None
        self._worker_id = uuid4().hex[:12]

    # -- ABC implementation -----------------------------------------------

    async def enqueue(self, item: DeliveryItem) -> None:
        item.status = DeliveryItemStatus.PENDING
        await self._queue.put(item)
        logger.debug(
            "Enqueued %s for room %s (depth=%d)",
            item.id,
            item.room_id,
            self._queue.qsize(),
        )

    async def dequeue(
        self,
        worker_id: str,
        batch_size: int = 1,
        timeout: float = 5.0,
    ) -> list[DeliveryItem]:
        items: list[DeliveryItem] = []
        try:
            first = await asyncio.wait_for(self._queue.get(), timeout=timeout)
            first.status = DeliveryItemStatus.IN_PROGRESS
            first.worker_id = worker_id
            self._in_flight[first.id] = first
            items.append(first)
        except TimeoutError:
            return items

        # Drain up to batch_size without blocking
        while len(items) < batch_size:
            try:
                item = self._queue.get_nowait()
                item.status = DeliveryItemStatus.IN_PROGRESS
                item.worker_id = worker_id
                self._in_flight[item.id] = item
                items.append(item)
            except asyncio.QueueEmpty:
                break

        return items

    async def ack(self, item_id: str) -> None:
        item = self._in_flight.pop(item_id, None)
        if item is not None:
            status = item.outcome.status if item.outcome is not None else "sent"
            item.status = {
                "sent": DeliveryItemStatus.DELIVERED,
                "blocked": DeliveryItemStatus.BLOCKED,
            }.get(status, DeliveryItemStatus.UNKNOWN)
            logger.debug("Acked %s", item_id)

    async def nack(self, item_id: str, error: str | None = None) -> None:
        item = self._in_flight.pop(item_id, None)
        if item is None:
            return

        item.retry_count += 1
        item.error = error

        if item.retry_count > item.max_retries:
            item.status = DeliveryItemStatus.DEAD_LETTER
            item.error = error or "max retries exceeded"
            self._dead_letter.append(item)
            logger.warning(
                "Dead-lettered %s after %d retries: %s",
                item_id,
                item.max_retries,
                error,
            )
            return
        item.status = DeliveryItemStatus.PENDING
        item.worker_id = None
        delay = retry_delay(item.retry_count, self._retry_delay, self._max_retry_delay)
        handle = asyncio.get_running_loop().call_later(delay, self._requeue, item_id)
        self._delayed[item_id] = (item, handle)
        logger.debug(
            "Retrying %s in %.1fs (retry %d/%d)",
            item_id,
            delay,
            item.retry_count,
            item.max_retries,
        )

    def _requeue(self, item_id: str) -> None:
        """Queue a retried item again once its delay has passed."""
        entry = self._delayed.pop(item_id, None)
        if entry is None:
            return
        item = entry[0]
        try:
            self._queue.put_nowait(item)
        except asyncio.QueueFull:
            item.status = DeliveryItemStatus.DEAD_LETTER
            item.error = "queue full on retry"
            self._dead_letter.append(item)
            logger.warning("Dead-lettered %s — queue full on retry", item_id)

    async def dead_letter(self, item_id: str, error: str) -> None:
        item = self._in_flight.pop(item_id, None)
        if item is None:
            return
        item.status = DeliveryItemStatus.DEAD_LETTER
        item.error = error
        self._dead_letter.append(item)

    async def get_queue_depth(self) -> int:
        """Pending items, those waiting out a retry delay included."""
        return self._queue.qsize() + len(self._delayed)

    async def get_dead_letter_items(self, limit: int = 50) -> list[DeliveryItem]:
        refuse_negative(limit=limit)
        return list(islice(reversed(self._dead_letter), limit))

    # -- Lifecycle --------------------------------------------------------

    async def start(self, kit: RoomKit) -> None:
        """Start the background worker loop."""
        if self._worker_task is not None:
            return
        self._kit = kit
        self._worker_task = asyncio.create_task(
            run_worker_loop(
                self,
                kit,
                self._worker_id,
                batch_size=5,
                poll_timeout=2.0,
            ),
            name="delivery-worker",
        )
        logger.info("In-memory delivery worker started (id=%s)", self._worker_id)

    async def close(self) -> None:
        """Stop the worker loop.  In-flight items, and those waiting out a
        retry delay, are re-enqueued."""
        await self._cancel_worker_task()
        for _item, handle in self._delayed.values():
            handle.cancel()
        waiting = [item for item, _handle in self._delayed.values()]
        self._delayed.clear()
        # Re-enqueue any in-flight items so they aren't silently lost
        for item in [*self._in_flight.values(), *waiting]:
            item.status = DeliveryItemStatus.PENDING
            item.worker_id = None
            try:
                self._queue.put_nowait(item)
            except asyncio.QueueFull:
                item.status = DeliveryItemStatus.DEAD_LETTER
                item.error = "queue full at shutdown"
                self._dead_letter.append(item)
                logger.warning("Item %s dead-lettered at shutdown — queue full", item.id)
        self._in_flight.clear()
        logger.info("In-memory delivery worker stopped")
