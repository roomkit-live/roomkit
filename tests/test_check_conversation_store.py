"""Public contract check for third-party conversation stores."""

from __future__ import annotations

from pathlib import Path

import pytest

from roomkit.models.room import Room
from roomkit.store.memory import InMemoryStore
from roomkit.store.sqlite import SQLiteStore
from roomkit.testing import check_conversation_store


async def test_memory_store_contract() -> None:
    async def open_store() -> InMemoryStore:
        return InMemoryStore()

    await check_conversation_store(open_store)


async def test_file_store_contract(tmp_path: Path) -> None:
    count = 0

    async def open_store() -> SQLiteStore:
        nonlocal count
        count += 1
        return SQLiteStore(str(tmp_path / f"{count}.db"))

    await check_conversation_store(open_store)


async def test_a_broken_store_is_reported_and_closed() -> None:
    closed = False

    class LosesRooms(InMemoryStore):
        async def get_room(self, room_id: str) -> Room | None:
            return None

        async def close(self) -> None:
            nonlocal closed
            closed = True
            await super().close()

    async def open_store() -> LosesRooms:
        return LosesRooms()

    with pytest.raises(AssertionError, match="room"):
        await check_conversation_store(open_store)
    assert closed


async def test_each_check_gets_its_own_store_and_closes_it_before_the_next() -> None:
    active = False
    opened = 0

    class TrackedStore(InMemoryStore):
        async def close(self) -> None:
            nonlocal active
            assert active
            active = False
            await super().close()

    async def open_store() -> TrackedStore:
        nonlocal active, opened
        assert not active
        active = True
        opened += 1
        return TrackedStore()

    await check_conversation_store(open_store)
    assert opened > 1 and not active
