"""Room state, counters, lifecycle and ownership (RFC §14.3)."""

from __future__ import annotations

from datetime import timedelta

from roomkit.core.exceptions import RoomAlreadyExistsError, RoomNotFoundError
from roomkit.models.enums import RoomStatus
from roomkit.models.room import Room
from roomkit.models.task import Observation, Task
from roomkit.store.base import ConversationStore

from ._common import OTHER, ROOM, START, Check, commit, event, present, refuses, room, same


async def _duplicate_room(store: ConversationStore) -> None:
    original = await room(store)
    await refuses(RoomAlreadyExistsError, store.create_room(Room(id=ROOM, metadata={"x": 1})))
    same(await store.get_room(ROOM), original, "room after refused creation")


async def _round_trip(store: ConversationStore) -> None:
    data = Room(id=ROOM, organization_id="a", metadata={"labels": ["red"]})
    same(await store.create_room(data), data, "created room")
    same(await store.get_room(ROOM), data, "stored room")
    same(await store.room_exists(ROOM), True, "room exists")


async def _counters(store: ConversationStore) -> None:
    await room(store)
    await commit(store, event())
    await commit(store, event(1))
    read = present(await store.get_room(ROOM), "committed room")
    same((read.event_count, read.latest_index), (2, 1), "commit counters")


async def _delivery_cursor(store: ConversationStore) -> None:
    stale = await room(store)
    same(await store.get_delivered_index(ROOM), -1, "initial cursor")
    moves = [
        await store.advance_delivered_index(ROOM, i, force=force)
        for i, force in [(0, False), (0, False), (2, False), (2, True), (1, True)]
    ]
    same(moves, [True, False, False, True, False], "compare and set")
    await commit(store, event())
    await store.update_room(stale)
    same(await store.get_delivered_index(ROOM), 2, "retained cursor")
    same(present(await store.get_room(ROOM), "room").delivered_index, 2, "room cursor")
    same(await store.advance_delivered_index(OTHER, 0, force=True), False, "advance missing")
    same(await store.get_delivered_index(OTHER), -1, "missing cursor")


async def _stale_update(store: ConversationStore) -> None:
    stale = await room(store)
    await commit(store, event())
    updated = await store.update_room(stale.model_copy(update={"status": RoomStatus.PAUSED}))
    same((updated.status, updated.event_count), (RoomStatus.PAUSED, 1), "returned counters")
    read = present(await store.get_room(ROOM), "room")
    same(
        (read.status, read.event_count, read.latest_index),
        (RoomStatus.PAUSED, 1, 0),
        "stored counters",
    )


async def _missing_update(store: ConversationStore) -> None:
    await refuses(RoomNotFoundError, store.update_room(Room(id=ROOM)))
    same(await store.get_room(ROOM), None, "no upsert")


async def _activity(store: ConversationStore) -> None:
    await store.create_room(Room(id=ROOM, status=RoomStatus.PAUSED, paused_at=START))
    await commit(store, event())
    read = present(await store.get_room(ROOM), "paused room")
    same(
        (read.status, read.paused_at, read.timers.last_activity_at),
        (RoomStatus.PAUSED, START, None),
        "inactive commit",
    )
    await store.commit_event(ROOM, event(1))
    read = present(await store.get_room(ROOM), "resumed room")
    same((read.status, read.paused_at), (RoomStatus.ACTIVE, None), "active commit")
    present(read.timers.last_activity_at, "last activity")


async def _patch(store: ConversationStore) -> None:
    await store.create_room(Room(id=ROOM, metadata={"kept": 1, "gone": 2, "changed": 3}))
    updated = present(
        await store.patch_room_metadata(ROOM, {"changed": 4}, unset=["gone"]), "patch"
    )
    same(updated.metadata, {"kept": 1, "changed": 4}, "patched keys")
    same(await store.patch_room_metadata(OTHER, {}), None, "patch missing")


async def _delete(store: ConversationStore) -> None:
    await room(store)
    await commit(store, event())
    same(await store.delete_room(ROOM), True, "first deletion")
    same(await store.delete_room(ROOM), False, "repeated deletion")
    same(await store.get_room(ROOM), None, "deleted room")
    same(await store.list_events(ROOM), [], "deleted timeline")


def _note(room_id: str) -> Observation:
    return Observation(id=f"note_{room_id}", room_id=room_id, channel_id="sms", content="noted")


async def _own_observations(store: ConversationStore) -> None:
    await room(store)
    await room(store, OTHER)
    note = await store.add_observation(_note(ROOM))
    await store.add_observation(_note(OTHER))
    same(await store.list_observations(ROOM), [note], "room observations")


async def _absent_status(store: ConversationStore) -> None:
    await room(store)
    same(await store.find_rooms(status="closed"), [], "closed rooms")


async def _missing_side_effects(store: ConversationStore) -> None:
    await refuses(RoomNotFoundError, store.add_task(Task(id="t1", room_id=ROOM, title="test")))
    await refuses(RoomNotFoundError, store.add_observation(_note(ROOM)))
    await room(store)
    same(await store.get_task("t1"), None, "orphan task")
    same(await store.list_observations(ROOM), [], "orphan observation")


async def _delete_side_effects(store: ConversationStore) -> None:
    await room(store)
    task = await store.add_task(Task(id="t1", room_id=ROOM, title="test"))
    await store.add_observation(_note(ROOM))
    same(await store.get_task(task.id), task, "task before deletion")
    await store.delete_room(ROOM)
    same(await store.get_task(task.id), None, "deleted task")
    same(await store.list_tasks(ROOM), [], "deleted room's tasks")
    same(await store.list_observations(ROOM), [], "deleted room's observations")


async def _private_state(store: ConversationStore) -> None:
    await room(store)
    original = {"nested": {"value": 1}}
    await store.set_private_state(ROOM, "key", original)
    original["nested"]["value"] = 2
    read = present(await store.get_private_state(ROOM, "key"), "private state")
    same(read, {"nested": {"value": 1}}, "private write snapshot")
    read.clear()
    same(
        await store.get_private_state(ROOM, "key"),
        {"nested": {"value": 1}},
        "private read snapshot",
    )
    same(present(await store.get_room(ROOM), "room").metadata, {}, "private key hidden")
    await store.set_private_state(ROOM, "key", None)
    same(await store.get_private_state(ROOM, "key"), None, "cleared private key")
    await store.set_private_state(ROOM, "key", original)
    await store.delete_room(ROOM)
    same(await store.get_private_state(ROOM, "key"), None, "private state after deletion")
    await store.set_private_state(ROOM, "key", original)
    same(await store.get_private_state(ROOM, "key"), None, "missing room private write")


async def _oldest_first(store: ConversationStore) -> None:
    later = await store.create_room(Room(id=OTHER, created_at=START + timedelta(seconds=1)))
    first = await room(store)
    same(await store.list_rooms(), [first, later], "room order")
    same(await store.list_rooms(offset=1, limit=1), [later], "room page")


async def _filters(store: ConversationStore) -> None:
    wanted = await store.create_room(Room(id=ROOM, organization_id="a", metadata={"tag": "blue"}))
    for i, changes in enumerate(
        [{"organization_id": "b"}, {"status": RoomStatus.PAUSED}, {"metadata": {}}]
    ):
        await store.create_room(wanted.model_copy(update={"id": f"other_{i}", **changes}))
    same(
        await store.find_rooms(
            organization_id="a", status="active", metadata_filter={"tag": "blue"}
        ),
        [wanted],
        "room predicates",
    )


CHECKS: tuple[Check, ...] = (
    _duplicate_room,
    _round_trip,
    _counters,
    _delivery_cursor,
    _stale_update,
    _missing_update,
    _activity,
    _patch,
    _delete,
    _own_observations,
    _absent_status,
    _missing_side_effects,
    _delete_side_effects,
    _private_state,
    _oldest_first,
    _filters,
)
