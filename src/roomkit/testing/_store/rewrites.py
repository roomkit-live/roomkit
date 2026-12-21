"""Atomic changes to an event, its index and its key (RFC §13.4, §14.3)."""

from __future__ import annotations

from roomkit.core.exceptions import (
    EventIndexTakenError,
    EventNotFoundError,
    IdempotencyKeyTakenError,
)
from roomkit.models.event import RoomEvent
from roomkit.store.base import ConversationStore

from ._common import ROOM, Check, change, commit, event, refuses, room, same


async def _collision(store: ConversationStore, target: RoomEvent, error: type[Exception]) -> None:
    await room(store)
    original = await commit(store, event(key="one"))
    other = await commit(store, event(1, key="two"))
    await refuses(error, store.update_event(target))
    await refuses(error, commit(store, change(9, 0), target))
    await refuses(error, store.write_change_target(ROOM, target))
    same(await store.list_events(ROOM), [original, other], "unchanged records")
    same(
        await store.get_event_by_idempotency_key(ROOM, "one", channel_id="sms"),
        original,
        "unchanged key",
    )
    same((await commit(store, event(3))).index, 2, "sequence after refusal")


async def _occupied_index(store: ConversationStore) -> None:
    await _collision(store, event(key="one").model_copy(update={"index": 1}), EventIndexTakenError)


async def _occupied_key(store: ConversationStore) -> None:
    await _collision(store, event(key="two"), IdempotencyKeyTakenError)


async def _same_key(store: ConversationStore) -> None:
    await room(store)
    old = await commit(store, event(key="first"))
    edit = change(1, 0).model_copy(update={"idempotency_key": "next"})
    await refuses(IdempotencyKeyTakenError, commit(store, edit, event(key="next")))
    same(await store.list_events(ROOM), [old], "conflicting change")
    same(await store.check_idempotency(ROOM, "next", channel_id="sms"), False, "refused key")


async def _handover(store: ConversationStore) -> None:
    await room(store)
    await commit(store, event(key="first"))
    edit = change(1, 0).model_copy(update={"idempotency_key": "first"})
    target = event(key="next")
    written = await commit(store, edit, target)
    same(
        await store.get_event_by_idempotency_key(ROOM, "first", channel_id="sms"),
        written,
        "transferred key",
    )
    same(
        await store.get_event_by_idempotency_key(ROOM, "next", channel_id="sms"),
        target,
        "target key",
    )


async def _target_first(store: ConversationStore) -> None:
    await room(store)
    original = [await commit(store, event(i, key=key)) for i, key in enumerate(["k1", "k5", "kt"])]
    moved = original[2].model_copy(update={"index": 0})
    cases = [
        ("k1", event(7), EventNotFoundError),
        ("k1", moved, EventIndexTakenError),
        ("k1", event(2, key="k5"), IdempotencyKeyTakenError),
        ("k2", event(7, key="k2"), EventNotFoundError),
        ("k2", moved.model_copy(update={"idempotency_key": "k2"}), EventIndexTakenError),
    ]
    for key, target, error in cases:
        edit = change(3, 7 if target.id == "evt_7" else 2).model_copy(
            update={"idempotency_key": key}
        )
        await refuses(error, commit(store, edit, target))
    same(await store.list_events(ROOM), original, "refusal order and atomicity")


async def _move(store: ConversationStore) -> None:
    await room(store)
    first = await commit(store, event())
    moved = first.model_copy(update={"index": 7})
    await store.update_event(moved)
    same((await store.add_event_auto_index(ROOM, event(1))).index, 8, "sequence after update")
    await store.write_change_target(ROOM, moved.model_copy(update={"index": 10}))
    same((await commit(store, event(2))).index, 11, "sequence after target write")
    edited = await commit(store, change(3, 0), moved.model_copy(update={"index": 13}))
    same(edited.index, 14, "sequence after edit")


CHECKS: tuple[Check, ...] = (
    _occupied_index,
    _occupied_key,
    _same_key,
    _handover,
    _target_first,
    _move,
)
