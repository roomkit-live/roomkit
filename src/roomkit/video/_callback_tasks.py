"""Coordination between asynchronous device notifications and RoomKit shutdown."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from typing import Any

from roomkit.core.task_utils import (
    awaited_by_the_current_task,
    log_task_exception,
    spared_by_close,
    wait_for_unspared,
)


class VideoCallbackTasks:
    """Track a video backend's asynchronous notifications through shutdown.

    The backend owns one instance. Once its readers stop, call `drain()`
    outside any device lock. A listener can itself initiate or join shutdown.
    """

    def __init__(self) -> None:
        self._pending: set[asyncio.Task[None]] = set()

    def start(self, notify: Callable[[], Coroutine[Any, Any, None]]) -> None:
        """Schedule one notification and track work its listeners await."""
        task = asyncio.create_task(self._run(notify))
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)
        task.add_done_callback(log_task_exception)

    async def _run(self, notify: Callable[[], Coroutine[Any, Any, None]]) -> None:
        with awaited_by_the_current_task():
            await notify()

    async def drain(self) -> None:
        """Wait for listeners, except those waiting for this shutdown."""
        if asyncio.current_task() not in self._pending:
            await wait_for_unspared(lambda: self._pending - spared_by_close())
