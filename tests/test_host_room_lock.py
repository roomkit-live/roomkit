"""A provider outside RoomKit can lend a live room lock to the kit (RFC §13.5)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import pytest

from roomkit import RoomKit, RoomLockManager, track_host_room_lock


class ExternalLocks(RoomLockManager):
    """Fail immediately if a nested call would wait for its own lock."""

    def __init__(self) -> None:
        self.held: set[str] = set()
        self.acquired: list[str] = []

    @asynccontextmanager
    async def _acquire(self, room: str) -> AsyncGenerator[None, None]:
        assert room not in self.held
        self.held.add(room)
        self.acquired.append(room)
        try:
            yield
        finally:
            self.held.remove(room)

    @asynccontextmanager
    async def locked(self, room_id: str) -> AsyncGenerator[None, None]:
        async with track_host_room_lock(self, room_id, self._acquire(room_id)):
            yield


async def test_external_lock_lends_the_room_to_the_kit() -> None:
    manager = ExternalLocks()
    kit = RoomKit(lock_manager=manager)
    try:
        await kit.create_room(room_id="r1")
        manager.acquired.clear()
        async with manager.locked("r1"):
            updated = await kit.update_room_metadata("r1", {"stage": "ready"})
            assert updated.metadata["stage"] == "ready"
            assert manager.held == {"r1"}
        assert manager.held == set()
        assert manager.acquired == ["r1"]
    finally:
        await kit.close()


async def test_external_lock_expires_in_an_inherited_context() -> None:
    manager = ExternalLocks()
    resume = asyncio.Event()

    async def child() -> None:
        await resume.wait()
        async with manager.locked("r1"):
            assert manager.held == {"r1"}

    async with manager.locked("r1"):
        task = asyncio.create_task(child())
    resume.set()
    await task
    assert manager.acquired == ["r1", "r1"]


async def test_external_lock_is_scoped_and_released_on_error() -> None:
    first, second = ExternalLocks(), ExternalLocks()
    with pytest.raises(ValueError, match="operation failed"):
        async with first.locked("r1"), second.locked("r1"), first.locked("r2"):
            assert first.held == {"r1", "r2"}
            assert second.held == {"r1"}
            raise ValueError("operation failed")
    async with first.locked("r1"):
        assert first.held == {"r1"}
    assert first.acquired == ["r1", "r2", "r1"]
    assert not second.held
