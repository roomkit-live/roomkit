"""Replies and change records affected by an event deletion (RFC §10.3)."""

from __future__ import annotations

from roomkit.models.event import RoomEvent
from roomkit.store.base import ConversationStore

from ._common import OTHER, ROOM, Check, change, commit, event, present, room, same


def _thread() -> list[RoomEvent]:
    return [event(), event(1, parent=0), event(2), event(3, parent=0), event(4, parent=3)]


async def _delete(
    store: ConversationStore,
    rows: list[RoomEvent],
    removed: list[int],
    left: list[int],
    *,
    target: int = 0,
    cascade: bool = True,
) -> None:
    await room(store)
    for item in rows:
        await store.add_event(item)
    deleted = await store.delete_event(ROOM, f"evt_{target}", cascade_replies=cascade)
    same([e.id for e in deleted], [f"evt_{i}" for i in removed], "deleted ids in order")
    same(
        [e.id for e in await store.list_events(ROOM)], [f"evt_{i}" for i in left], "remaining ids"
    )


async def _other_room(store: ConversationStore) -> None:
    await room(store)
    await room(store, OTHER)
    item = await commit(store, event())
    same(await store.delete_event(OTHER, item.id), [], "other room")
    same(await store.get_event(item.id), item, "original event")


async def _one_level(store: ConversationStore) -> None:
    await _delete(store, _thread(), [0, 1, 3], [2, 4])


async def _order(store: ConversationStore) -> None:
    await _delete(store, [event(), change(1, 0), event(2, parent=0)], [0, 2, 1], [])


async def _reply_and_change(store: ConversationStore) -> None:
    both = change(1, 0).model_copy(update={"parent_event_id": "evt_0"})
    await _delete(store, [event(), both, event(2, parent=0)], [0, 1, 2], [])
    await store.delete_room(ROOM)
    await _delete(store, [event(), both, event(2, parent=0)], [0, 1], [2], cascade=False)


async def _no_cascade(store: ConversationStore) -> None:
    await _delete(store, _thread(), [0], [1, 2, 3, 4], cascade=False)


async def _reply(store: ConversationStore) -> None:
    await _delete(store, _thread(), [3, 4], [0, 1, 2], target=3)


async def _edits(store: ConversationStore) -> None:
    rows = _thread() + [change(5, 0), change(6, 2), change(7, 1)]
    await _delete(store, rows, [0, 1, 3, 5, 7], [2, 4, 6])


async def _change_of_change(store: ConversationStore) -> None:
    await _delete(store, [event(), change(1, 0), change(2, 1)], [0, 1], [2])


async def _edits_without_cascade(store: ConversationStore) -> None:
    await _delete(store, _thread() + [change(5, 0)], [0, 5], [1, 2, 3, 4], cascade=False)


async def _missing(store: ConversationStore) -> None:
    await _delete(store, _thread(), [], [0, 1, 2, 3, 4], target=8)


async def _lookup(store: ConversationStore) -> None:
    await room(store)
    await room(store, OTHER)
    item = await store.add_event(event(room_id=OTHER))
    same(await store.get_event(item.id), item, "global event lookup")


async def _marked_edits(store: ConversationStore) -> None:
    await room(store)
    original = await commit(store, event())
    other = await commit(store, event(1))
    edit = await commit(store, change(2, 0), original)
    kept = await commit(store, change(3, 1), other)
    deleted = original.model_copy(update={"metadata": {"deleted": True}})
    await commit(store, change(4, 0, delete=True), deleted)
    marked = present(await store.get_event(edit.id), "edit of deleted target")
    same(marked.metadata.get("deleted"), True, "edit marked deleted")
    same(marked.content, edit.content, "preserved edit")
    same(await store.get_event(kept.id), kept, "unrelated edit")


CHECKS: tuple[Check, ...] = (
    _other_room,
    _one_level,
    _order,
    _reply_and_change,
    _no_cascade,
    _reply,
    _edits,
    _change_of_change,
    _edits_without_cascade,
    _missing,
    _lookup,
    _marked_edits,
)
