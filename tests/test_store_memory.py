"""Tests for InMemoryStore."""

from __future__ import annotations

import pytest

from roomkit import EventIndexTakenError
from roomkit.models.channel import ChannelBinding
from roomkit.models.enums import ChannelType, RoomStatus
from roomkit.models.identity import Identity
from roomkit.models.participant import Participant
from roomkit.models.room import Room
from roomkit.models.task import Observation, Task
from roomkit.store.memory import InMemoryStore
from tests.conftest import make_event


class TestRoomOperations:
    async def test_create_and_get(self, store: InMemoryStore) -> None:
        room = Room(id="r1")
        await store.create_room(room)
        result = await store.get_room("r1")
        assert result is not None
        assert result.id == "r1"

    async def test_get_nonexistent(self, store: InMemoryStore) -> None:
        assert await store.get_room("nope") is None

    async def test_update_room(self, store: InMemoryStore) -> None:
        room = Room(id="r1")
        await store.create_room(room)
        room.status = RoomStatus.CLOSED
        await store.update_room(room)
        result = await store.get_room("r1")
        assert result is not None
        assert result.status == RoomStatus.CLOSED

    async def test_delivered_index_defaults_to_minus_one(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        room = await store.get_room("r1")
        assert room is not None
        assert room.delivered_index == -1

    async def test_advance_delivered_index_in_order(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        assert await store.advance_delivered_index("r1", 0) is True
        assert await store.advance_delivered_index("r1", 1) is True
        room = await store.get_room("r1")
        assert room is not None
        assert room.delivered_index == 1

    async def test_advance_delivered_index_refuses_gap(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        assert await store.advance_delivered_index("r1", 2) is False
        room = await store.get_room("r1")
        assert room is not None
        assert room.delivered_index == -1

    async def test_advance_delivered_index_refuses_regress(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        await store.advance_delivered_index("r1", 0)
        await store.advance_delivered_index("r1", 1)
        assert await store.advance_delivered_index("r1", 1) is False
        assert await store.advance_delivered_index("r1", 0) is False

    async def test_advance_delivered_index_force_skips_gap(self, store: InMemoryStore) -> None:
        """The delivery-gap skip policy: force jumps over a hole, never back."""
        await store.create_room(Room(id="r1"))
        assert await store.advance_delivered_index("r1", 5, force=True) is True
        room = await store.get_room("r1")
        assert room is not None
        assert room.delivered_index == 5
        assert await store.advance_delivered_index("r1", 3, force=True) is False

    async def test_advance_delivered_index_unknown_room(self, store: InMemoryStore) -> None:
        assert await store.advance_delivered_index("nope", 0) is False

    async def test_update_room_never_rewinds_delivered_index(self, store: InMemoryStore) -> None:
        """A stale Room copy must not move the store-managed lane cursor."""
        await store.create_room(Room(id="r1"))
        stale = await store.get_room("r1")
        assert stale is not None
        await store.advance_delivered_index("r1", 0)
        await store.update_room(stale.model_copy(update={"status": RoomStatus.CLOSED}))
        room = await store.get_room("r1")
        assert room is not None
        assert room.status == RoomStatus.CLOSED
        assert room.delivered_index == 0

    async def test_patch_room_metadata_merges(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1", metadata={"a": 1, "keep": "x"}))
        result = await store.patch_room_metadata("r1", {"a": 2, "b": 3})
        assert result is not None
        assert result.metadata == {"a": 2, "keep": "x", "b": 3}
        stored = await store.get_room("r1")
        assert stored is not None
        assert stored.metadata == {"a": 2, "keep": "x", "b": 3}

    async def test_patch_room_metadata_unset(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1", metadata={"drop": 1, "keep": 2}))
        result = await store.patch_room_metadata("r1", {"new": 3}, unset=["drop"])
        assert result is not None
        assert result.metadata == {"keep": 2, "new": 3}

    async def test_patch_room_metadata_nonexistent(self, store: InMemoryStore) -> None:
        assert await store.patch_room_metadata("nope", {"a": 1}) is None

    async def test_delete_room(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        assert await store.delete_room("r1") is True
        assert await store.get_room("r1") is None

    async def test_delete_nonexistent(self, store: InMemoryStore) -> None:
        assert await store.delete_room("nope") is False

    async def test_list_rooms(self, store: InMemoryStore) -> None:
        for i in range(5):
            await store.create_room(Room(id=f"r{i}"))
        rooms = await store.list_rooms()
        assert len(rooms) == 5

    async def test_list_rooms_pagination(self, store: InMemoryStore) -> None:
        for i in range(10):
            await store.create_room(Room(id=f"r{i}"))
        page1 = await store.list_rooms(offset=0, limit=3)
        page2 = await store.list_rooms(offset=3, limit=3)
        assert len(page1) == 3
        assert len(page2) == 3
        assert page1[0].id != page2[0].id


class TestEventOperations:
    async def test_add_and_get(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        event = make_event(room_id="r1")
        await store.add_event(event)
        result = await store.get_event(event.id)
        assert result is not None
        assert result.id == event.id

    async def test_an_index_an_update_moved_an_event_to_is_held(
        self, store: InMemoryStore
    ) -> None:
        # RFC §8.1: the index an update writes is held like any other.
        await store.create_room(Room(id="r1"))
        event = await store.add_event(make_event(room_id="r1", index=0))
        await store.update_event(event.model_copy(update={"index": 10}))
        with pytest.raises(EventIndexTakenError):
            await store.add_event(make_event(room_id="r1", index=10))

    async def test_get_nonexistent(self, store: InMemoryStore) -> None:
        assert await store.get_event("nope") is None

    async def test_list_events(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        for i in range(5):
            await store.add_event(make_event(room_id="r1", body=f"msg{i}", index=i))
        events = await store.list_events("r1")
        assert len(events) == 5

    async def test_list_events_pagination(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        for i in range(10):
            await store.add_event(make_event(room_id="r1", body=f"msg{i}", index=i))
        page = await store.list_events("r1", offset=2, limit=3)
        assert len(page) == 3

    async def test_list_events_default_returns_oldest_page(self, store: InMemoryStore) -> None:
        """The offset default is the *head* of the room — oldest events first."""
        await store.create_room(Room(id="r1"))
        for i in range(10):
            await store.add_event(make_event(room_id="r1", body=f"msg{i}", index=i))
        page = await store.list_events("r1", limit=3)
        assert [e.content.body for e in page] == ["msg0", "msg1", "msg2"]

    async def test_list_events_newest_first_returns_latest_page(
        self, store: InMemoryStore
    ) -> None:
        """``newest_first`` returns the most recent ``limit`` events, still in
        ascending chronological order — the shape a reconnect snapshot needs so
        it shows recent history instead of the room's opening events."""
        await store.create_room(Room(id="r1"))
        for i in range(10):
            await store.add_event(make_event(room_id="r1", body=f"msg{i}", index=i))
        page = await store.list_events("r1", limit=3, newest_first=True)
        assert [e.content.body for e in page] == ["msg7", "msg8", "msg9"]

    async def test_list_events_newest_first_with_offset(self, store: InMemoryStore) -> None:
        """Offset counts back from the newest end when ``newest_first`` is set."""
        await store.create_room(Room(id="r1"))
        for i in range(10):
            await store.add_event(make_event(room_id="r1", body=f"msg{i}", index=i))
        page = await store.list_events("r1", limit=3, offset=3, newest_first=True)
        assert [e.content.body for e in page] == ["msg4", "msg5", "msg6"]

    async def test_list_events_newest_first_short_room(self, store: InMemoryStore) -> None:
        """Fewer events than ``limit``: return them all, ascending, no crash."""
        await store.create_room(Room(id="r1"))
        for i in range(2):
            await store.add_event(make_event(room_id="r1", body=f"msg{i}", index=i))
        page = await store.list_events("r1", limit=100, newest_first=True)
        assert [e.content.body for e in page] == ["msg0", "msg1"]

    async def test_idempotency_check(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        event = make_event(room_id="r1", idempotency_key="key1")
        await store.add_event(event)
        assert await store.check_idempotency("r1", "key1", channel_id="ch1") is True
        assert await store.check_idempotency("r1", "key2", channel_id="ch1") is False
        # A key is unique per room and per source channel (RFC §13.4).
        assert await store.check_idempotency("r1", "key1", channel_id="ch2") is False

    async def test_event_count(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        assert await store.get_event_count("r1") == 0
        await store.add_event(make_event(room_id="r1"))
        assert await store.get_event_count("r1") == 1


class TestDeleteEvent:
    async def test_delete_releases_idempotency_key(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        event = make_event(room_id="r1", idempotency_key="key1")
        await store.add_event(event)
        await store.delete_event("r1", event.id)
        assert await store.check_idempotency("r1", "key1", channel_id="ch1") is False

    async def test_commit_after_deleting_latest_keeps_index_monotonic(
        self, store: InMemoryStore
    ) -> None:
        """Deleting history must never make a later commit reuse an index."""
        await store.create_room(Room(id="r1"))
        first = await store.commit_event("r1", make_event(room_id="r1", body="first"))
        second = await store.commit_event("r1", make_event(room_id="r1", body="second"))

        await store.delete_event("r1", second.id)
        third = await store.commit_event("r1", make_event(room_id="r1", body="third"))

        assert [first.index, second.index, third.index] == [0, 1, 2]
        assert [event.index for event in await store.list_events("r1")] == [0, 2]


class TestBindingOperations:
    async def test_add_and_get(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        binding = ChannelBinding(channel_id="ch1", room_id="r1", channel_type=ChannelType.SMS)
        await store.add_binding(binding)
        result = await store.get_binding("r1", "ch1")
        assert result is not None
        assert result.channel_id == "ch1"

    async def test_get_nonexistent(self, store: InMemoryStore) -> None:
        assert await store.get_binding("r1", "nope") is None

    async def test_update_binding(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        binding = ChannelBinding(channel_id="ch1", room_id="r1", channel_type=ChannelType.SMS)
        await store.add_binding(binding)
        binding.muted = True
        await store.update_binding(binding)
        result = await store.get_binding("r1", "ch1")
        assert result is not None
        assert result.muted is True

    async def test_remove_binding(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        binding = ChannelBinding(channel_id="ch1", room_id="r1", channel_type=ChannelType.SMS)
        await store.add_binding(binding)
        assert await store.remove_binding("r1", "ch1") is True
        assert await store.get_binding("r1", "ch1") is None

    async def test_remove_nonexistent(self, store: InMemoryStore) -> None:
        assert await store.remove_binding("r1", "nope") is False

    async def test_list_bindings(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        for i in range(3):
            await store.add_binding(
                ChannelBinding(channel_id=f"ch{i}", room_id="r1", channel_type=ChannelType.SMS)
            )
        bindings = await store.list_bindings("r1")
        assert len(bindings) == 3


class TestParticipantOperations:
    async def test_add_and_get(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        p = Participant(id="p1", room_id="r1", channel_id="ch1")
        await store.add_participant(p)
        result = await store.get_participant("r1", "p1")
        assert result is not None
        assert result.id == "p1"

    async def test_list_participants(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        for i in range(3):
            await store.add_participant(Participant(id=f"p{i}", room_id="r1", channel_id=f"ch{i}"))
        participants = await store.list_participants("r1")
        assert len(participants) == 3

    async def test_update_participant(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        p = Participant(id="p1", room_id="r1", channel_id="ch1")
        await store.add_participant(p)
        p.display_name = "Alice"
        await store.update_participant(p)
        result = await store.get_participant("r1", "p1")
        assert result is not None
        assert result.display_name == "Alice"


class TestReadTracking:
    async def test_unread_count_initial(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        for index in range(3):
            await store.add_event(make_event(room_id="r1", index=index))
        count = await store.get_unread_count("r1", "ch1")
        assert count == 3

    async def test_mark_read(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        events = []
        for index in range(3):
            e = make_event(room_id="r1", index=index)
            await store.add_event(e)
            events.append(e)
        await store.mark_read("r1", "ch1", events[1].id)
        count = await store.get_unread_count("r1", "ch1")
        assert count == 1

    async def test_mark_all_read(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        for index in range(3):
            await store.add_event(make_event(room_id="r1", index=index))
        await store.mark_all_read("r1", "ch1")
        count = await store.get_unread_count("r1", "ch1")
        assert count == 0

    async def test_list_read_markers(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        events = []
        for index in range(3):
            e = make_event(room_id="r1", index=index)
            await store.add_event(e)
            events.append(e)
        await store.mark_read("r1", "ch1", events[2].id)
        await store.mark_read("r1", "ch2", events[0].id)
        markers = await store.list_read_markers("r1")
        assert markers == {"ch1": 2, "ch2": 0}


class TestIdentityOperations:
    async def test_create_and_get(self, store: InMemoryStore) -> None:
        identity = Identity(
            id="id1",
            display_name="Alice",
            channel_addresses={"sms": ["+15551234567"]},
        )
        await store.create_identity(identity)
        result = await store.get_identity("id1")
        assert result is not None
        assert result.display_name == "Alice"

    async def test_get_nonexistent(self, store: InMemoryStore) -> None:
        assert await store.get_identity("nope") is None

    async def test_resolve_by_address(self, store: InMemoryStore) -> None:
        identity = Identity(
            id="id1",
            channel_addresses={"sms": ["+15551234567"]},
        )
        await store.create_identity(identity)
        result = await store.resolve_identity("sms", "+15551234567")
        assert result is not None
        assert result.id == "id1"

    async def test_resolve_unknown_address(self, store: InMemoryStore) -> None:
        result = await store.resolve_identity("sms", "+10000000000")
        assert result is None

    async def test_link_address(self, store: InMemoryStore) -> None:
        identity = Identity(id="id1")
        await store.create_identity(identity)
        await store.link_address("id1", "email", "alice@example.com")

        result = await store.resolve_identity("email", "alice@example.com")
        assert result is not None
        assert result.id == "id1"

        # Verify the address was added to the identity model
        fetched = await store.get_identity("id1")
        assert fetched is not None
        assert "alice@example.com" in fetched.channel_addresses.get("email", [])

    async def test_multiple_addresses_same_channel(self, store: InMemoryStore) -> None:
        identity = Identity(
            id="id1",
            channel_addresses={"sms": ["+15551111111", "+15552222222"]},
        )
        await store.create_identity(identity)
        r1 = await store.resolve_identity("sms", "+15551111111")
        r2 = await store.resolve_identity("sms", "+15552222222")
        assert r1 is not None and r1.id == "id1"
        assert r2 is not None and r2.id == "id1"


class TestTaskOperations:
    async def test_add_and_get(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        task = Task(id="t1", room_id="r1", title="Follow up")
        await store.add_task(task)
        result = await store.get_task("t1")
        assert result is not None
        assert result.title == "Follow up"

    async def test_get_nonexistent(self, store: InMemoryStore) -> None:
        assert await store.get_task("nope") is None

    async def test_list_tasks_by_room(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        await store.create_room(Room(id="r2"))
        await store.add_task(Task(id="t1", room_id="r1", title="Task 1"))
        await store.add_task(Task(id="t2", room_id="r1", title="Task 2"))
        await store.add_task(Task(id="t3", room_id="r2", title="Task 3"))
        tasks = await store.list_tasks("r1")
        assert len(tasks) == 2

    async def test_list_tasks_by_status(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        await store.add_task(Task(id="t1", room_id="r1", title="Pending", status="pending"))
        await store.add_task(Task(id="t2", room_id="r1", title="Done", status="completed"))
        pending = await store.list_tasks("r1", status="pending")
        assert len(pending) == 1
        assert pending[0].title == "Pending"

    async def test_update_task(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        task = Task(id="t1", room_id="r1", title="Follow up")
        await store.add_task(task)
        task.status = "completed"
        await store.update_task(task)
        result = await store.get_task("t1")
        assert result is not None
        assert result.status == "completed"


class TestObservationOperations:
    async def test_add_and_list(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        obs = Observation(
            id="obs1",
            room_id="r1",
            channel_id="ai1",
            content="sentiment positive",
            category="sentiment",
        )
        await store.add_observation(obs)
        observations = await store.list_observations("r1")
        assert len(observations) == 1
        assert observations[0].category == "sentiment"

    async def test_list_by_room(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        await store.create_room(Room(id="r2"))
        await store.add_observation(
            Observation(id="obs1", room_id="r1", channel_id="ai1", content="a")
        )
        await store.add_observation(
            Observation(id="obs2", room_id="r2", channel_id="ai1", content="b")
        )
        r1_obs = await store.list_observations("r1")
        r2_obs = await store.list_observations("r2")
        assert len(r1_obs) == 1
        assert len(r2_obs) == 1


class TestConnectionTenure:
    """RMK-97 — a store with no pool inherits ``connection()`` as a no-op."""

    async def test_the_block_changes_nothing(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        await store.add_binding(
            ChannelBinding(channel_id="ch1", room_id="r1", channel_type=ChannelType.SMS)
        )

        async with store.connection():
            room = await store.get_room("r1")
            bindings = await store.list_bindings("r1")

        assert room is not None
        assert [b.channel_id for b in bindings] == ["ch1"]
        assert (room, bindings) == (await store.get_room("r1"), await store.list_bindings("r1"))

    async def test_it_is_not_a_transaction(self, store: InMemoryStore) -> None:
        """No rollback: what the block wrote before failing stays written.

        Stated as a test because the name invites the opposite assumption.
        """
        with pytest.raises(RuntimeError, match="boom"):
            async with store.connection():
                await store.create_room(Room(id="r1"))
                raise RuntimeError("boom")

        assert await store.get_room("r1") is not None

    async def test_a_nested_block_is_allowed(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))

        async with store.connection(), store.connection():
            assert await store.get_room("r1") is not None


class TestFindRooms:
    async def test_find_by_status(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1", status=RoomStatus.ACTIVE))
        await store.create_room(Room(id="r2", status=RoomStatus.CLOSED))
        await store.create_room(Room(id="r3", status=RoomStatus.ACTIVE))
        rooms = await store.find_rooms(status=RoomStatus.ACTIVE)
        assert len(rooms) == 2
        assert all(r.status == RoomStatus.ACTIVE for r in rooms)

    async def test_find_by_metadata(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1", metadata={"org": "acme", "tier": "premium"}))
        await store.create_room(Room(id="r2", metadata={"org": "globex", "tier": "basic"}))
        rooms = await store.find_rooms(metadata_filter={"org": "acme"})
        assert len(rooms) == 1
        assert rooms[0].id == "r1"

    async def test_find_no_match(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        rooms = await store.find_rooms(status=RoomStatus.CLOSED)
        assert len(rooms) == 0


class TestListEventsVisibilityFilter:
    async def test_visibility_filter(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        e1 = make_event(room_id="r1", body="public", visibility="all", index=0)
        e2 = make_event(room_id="r1", body="internal", visibility="internal", index=1)
        e3 = make_event(room_id="r1", body="public2", visibility="all", index=2)
        await store.add_event(e1)
        await store.add_event(e2)
        await store.add_event(e3)

        all_events = await store.list_events("r1")
        assert len(all_events) == 3

        public_only = await store.list_events("r1", visibility_filter="all")
        assert len(public_only) == 2

        internal_only = await store.list_events("r1", visibility_filter="internal")
        assert len(internal_only) == 1


class TestCursorPagination:
    async def test_after_index(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        for i in range(5):
            await store.add_event_auto_index("r1", make_event(room_id="r1", body=f"msg{i}"))
        events = await store.list_events("r1", after_index=1, limit=50)
        assert len(events) == 3
        assert all(e.index > 1 for e in events)

    async def test_before_index(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        for i in range(5):
            await store.add_event_auto_index("r1", make_event(room_id="r1", body=f"msg{i}"))
        events = await store.list_events("r1", before_index=3, limit=50)
        assert len(events) == 3
        assert all(e.index < 3 for e in events)
        # Results are in ascending order
        assert [e.index for e in events] == [0, 1, 2]

    async def test_before_index_returns_last_n(self, store: InMemoryStore) -> None:
        """before_index returns the *last* limit events before cursor."""
        await store.create_room(Room(id="r1"))
        for i in range(10):
            await store.add_event_auto_index("r1", make_event(room_id="r1", body=f"msg{i}"))
        # 10 events with indices 0..9; before_index=8 with limit=3
        # should return [5, 6, 7] — the last 3 before index 8
        events = await store.list_events("r1", before_index=8, limit=3)
        assert len(events) == 3
        assert [e.index for e in events] == [5, 6, 7]

    async def test_after_index_with_limit(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        for i in range(10):
            await store.add_event_auto_index("r1", make_event(room_id="r1", body=f"msg{i}"))
        events = await store.list_events("r1", after_index=2, limit=3)
        assert len(events) == 3
        assert events[0].index == 3

    async def test_mutually_exclusive(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        with pytest.raises(ValueError, match="mutually exclusive"):
            await store.list_events("r1", after_index=0, before_index=5)

    async def test_cursor_with_visibility_filter(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        for i in range(6):
            vis = "all" if i % 2 == 0 else "internal"
            await store.add_event_auto_index(
                "r1", make_event(room_id="r1", body=f"msg{i}", visibility=vis)
            )
        events = await store.list_events("r1", after_index=0, visibility_filter="all")
        # Indices 0,2,4 are "all" — after_index=0 means index>0 → indices 2,4
        assert len(events) == 2
        assert all(e.visibility == "all" for e in events)

    async def test_cursor_ignores_offset(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        for i in range(5):
            await store.add_event_auto_index("r1", make_event(room_id="r1", body=f"msg{i}"))
        # offset should be ignored when using cursor
        events = await store.list_events("r1", offset=100, after_index=1, limit=50)
        assert len(events) == 3

    async def test_empty_result(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        for i in range(3):
            await store.add_event_auto_index("r1", make_event(room_id="r1", body=f"msg{i}"))
        events = await store.list_events("r1", after_index=10)
        assert events == []

    async def test_auto_index_does_not_reuse_deleted_latest_index(
        self, store: InMemoryStore
    ) -> None:
        """The lower-level auto-index path owns a monotonic sequence too."""
        await store.create_room(Room(id="r1"))
        first = await store.add_event_auto_index("r1", make_event(room_id="r1", body="first"))
        second = await store.add_event_auto_index("r1", make_event(room_id="r1", body="second"))

        await store.delete_event("r1", second.id)
        third = await store.add_event_auto_index("r1", make_event(room_id="r1", body="third"))

        assert [first.index, second.index, third.index] == [0, 1, 2]


class TestDeleteRoomCleanup:
    async def test_events_cleaned_on_delete(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        e = make_event(room_id="r1")
        await store.add_event(e)
        assert await store.get_event(e.id) is not None

        await store.delete_room("r1")
        assert await store.get_event(e.id) is None
        assert await store.get_event_count("r1") == 0

    async def test_tasks_cleaned_on_delete(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        task = Task(id="t1", room_id="r1", title="Follow up")
        await store.add_task(task)
        assert await store.get_task("t1") is not None

        await store.delete_room("r1")
        assert await store.get_task("t1") is None
        assert await store.list_tasks("r1") == []

    async def test_observations_cleaned_on_delete(self, store: InMemoryStore) -> None:
        await store.create_room(Room(id="r1"))
        obs = Observation(
            id="obs1",
            room_id="r1",
            channel_id="ai1",
            content="test",
            category="test",
        )
        await store.add_observation(obs)
        assert await store.list_observations("r1") == [obs]

        await store.delete_room("r1")
        assert await store.list_observations("r1") == []

    async def test_full_cleanup_on_delete(self, store: InMemoryStore) -> None:
        """All related data is cleaned up when a room is deleted."""
        await store.create_room(Room(id="r1"))
        await store.add_event(make_event(room_id="r1", idempotency_key="k1"))
        await store.add_task(Task(id="t1", room_id="r1", title="T"))
        await store.add_observation(
            Observation(id="obs1", room_id="r1", channel_id="c1", content="x")
        )
        await store.add_binding(
            ChannelBinding(channel_id="ch1", room_id="r1", channel_type=ChannelType.SMS)
        )
        await store.add_participant(Participant(id="p1", room_id="r1", channel_id="ch1"))

        assert await store.delete_room("r1") is True

        # All data should be gone
        assert await store.get_room("r1") is None
        assert await store.get_event_count("r1") == 0
        assert await store.list_tasks("r1") == []
        assert await store.list_observations("r1") == []
        assert await store.list_bindings("r1") == []
        assert await store.list_participants("r1") == []


class TestFindLatestRoomIndex:
    """The participant→rooms candidate index behind find_latest_room.

    The index only narrows the candidate set; the full predicate re-runs
    per candidate, so these tests pin the observable behaviour through
    every write that maintains it.
    """

    async def _room_with_binding(
        self, store: InMemoryStore, room_id: str, participant_id: str
    ) -> None:
        await store.create_room(Room(id=room_id))
        await store.add_binding(
            ChannelBinding(
                channel_id=f"ch-{room_id}",
                room_id=room_id,
                channel_type=ChannelType.SMS,
                participant_id=participant_id,
            )
        )

    async def test_finds_via_binding_participant(self, store: InMemoryStore) -> None:
        await self._room_with_binding(store, "r1", "alice")
        room = await store.find_latest_room("alice", channel_type="sms")
        assert room is not None and room.id == "r1"

    async def test_channel_type_filter_applies_to_binding_matches(
        self, store: InMemoryStore
    ) -> None:
        await self._room_with_binding(store, "r1", "alice")
        assert await store.find_latest_room("alice", channel_type="email") is None

    async def test_participant_row_match_ignores_channel_type(self, store: InMemoryStore) -> None:
        """A Participant row is membership; the channel_type filter only
        narrows binding-based matches. Pinned: the index must not change it."""
        await store.create_room(Room(id="r1"))
        await store.add_participant(Participant(id="alice", room_id="r1", channel_id="ch-any"))
        room = await store.find_latest_room("alice", channel_type="email")
        assert room is not None and room.id == "r1"

    async def test_latest_wins_across_rooms(self, store: InMemoryStore) -> None:
        await self._room_with_binding(store, "r1", "alice")
        await self._room_with_binding(store, "r2", "alice")
        room = await store.find_latest_room("alice")
        assert room is not None and room.id == "r2"

    async def test_removed_binding_no_longer_matches(self, store: InMemoryStore) -> None:
        await self._room_with_binding(store, "r1", "alice")
        await store.remove_binding("r1", "ch-r1")
        assert await store.find_latest_room("alice") is None

    async def test_removed_binding_keeps_participant_row_match(self, store: InMemoryStore) -> None:
        await self._room_with_binding(store, "r1", "alice")
        await store.add_participant(Participant(id="alice", room_id="r1", channel_id="ch-any"))
        await store.remove_binding("r1", "ch-r1")
        room = await store.find_latest_room("alice")
        assert room is not None and room.id == "r1"

    async def test_deleted_room_no_longer_matches(self, store: InMemoryStore) -> None:
        await self._room_with_binding(store, "r1", "alice")
        await store.delete_room("r1")
        assert await store.find_latest_room("alice") is None

    async def test_unknown_participant_is_a_fast_none(self, store: InMemoryStore) -> None:
        await self._room_with_binding(store, "r1", "alice")
        assert await store.find_latest_room("mallory") is None

    async def test_update_binding_reassigning_participant_matches_new_pid(
        self, store: InMemoryStore
    ) -> None:
        await self._room_with_binding(store, "r1", "alice")
        binding = await store.get_binding("r1", "ch-r1")
        assert binding is not None
        await store.update_binding(binding.model_copy(update={"participant_id": "bob"}))
        room = await store.find_latest_room("bob")
        assert room is not None and room.id == "r1"


class TestEventOwnership:
    """RFC §14.4: the store owns stored events; reads share immutable snapshots."""

    async def test_mutating_a_written_event_does_not_reach_the_log(
        self, store: InMemoryStore
    ) -> None:
        await store.create_room(Room(id="r1"))
        event = make_event(room_id="r1", body="original")
        await store.commit_event("r1", event)
        # The caller's retained reference is theirs, not the log's.
        event.content.body = "tampered"  # type: ignore[union-attr]
        stored = (await store.get_conversation("r1", limit=10))[0]
        assert stored.content.body == "original"  # type: ignore[union-attr]

    async def test_reads_may_share_the_stored_snapshot(self, store: InMemoryStore) -> None:
        """Two reads can return the same object — callers rely on neither
        aliasing nor isolation, only on immutability (RFC §14.4)."""
        await store.create_room(Room(id="r1"))
        await store.commit_event("r1", make_event(room_id="r1", body="hello"))
        first = (await store.get_conversation("r1", limit=10))[0]
        second = (await store.get_conversation("r1", limit=10))[0]
        assert first.id == second.id
        assert first.content.body == second.content.body  # type: ignore[union-attr]


async def test_a_stored_identity_is_not_the_object_given() -> None:
    """RFC §14.4: a write copies in. An object the caller mutates afterwards changes
    neither what the store resolves nor what a replacement removes."""
    store = InMemoryStore()
    alice = Identity(id="alice", channel_addresses={"sms": ["+1"]})
    bob = Identity(id="bob", channel_addresses={"sms": ["+2"]})
    await store.create_identity(alice)
    await store.create_identity(bob)
    alice.channel_addresses["sms"].append("+2")
    alice.organization_id = "acme"
    stored = await store.resolve_identity("sms", "+1")
    assert stored is not None and stored.organization_id is None
    await store.create_identity(Identity(id="alice", channel_addresses={"sms": ["+1"]}))
    assert await store.resolve_identity("sms", "+2") == bob
