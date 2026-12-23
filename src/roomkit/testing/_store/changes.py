"""Change targets, hard deletes and counts (RFC §10.3 and §14.3)."""

from __future__ import annotations

from roomkit.core.exceptions import EventNotFoundError
from roomkit.models.enums import EventStatus
from roomkit.models.event import TextContent
from roomkit.models.store_filter import EventFilter
from roomkit.store.base import ConversationStore

from ._common import OTHER, ROOM, Check, change, commit, event, present, refuses, room, same


async def _delivery_results(store: ConversationStore) -> None:
    await room(store)
    original = await commit(store, event())
    await store.record_delivery_results(ROOM, original.id, {"sms": "failed"})
    await store.update_event(original.model_copy(update={"content": TextContent(body="new")}))
    await commit(
        store, change(1, 0), original.model_copy(update={"content": TextContent(body="updated")})
    )
    read = present(await store.get_event(original.id), "edited event")
    same(read.delivery_results, {"sms": "failed"}, "retained results")
    same(read.content, TextContent(body="updated"), "new body")


async def _update_with_change(store: ConversationStore) -> None:
    await room(store)
    original = await commit(store, event())
    edited = original.model_copy(update={"content": TextContent(body="corrected")})
    edit = await commit(store, change(1, 0), edited)
    same(await store.list_events(ROOM), [edited, edit], "target and change")


async def _gone_target(store: ConversationStore) -> None:
    await room(store)
    await refuses(EventNotFoundError, commit(store, change(1, 0), event()))
    same(await store.get_event("evt_1"), None, "change without target")
    same((await commit(store, event(2))).index, 0, "sequence after missing target")


async def _another_target(store: ConversationStore) -> None:
    await room(store)
    await room(store, OTHER)
    original = await store.add_event(event(room_id=OTHER))
    await refuses(EventNotFoundError, commit(store, change(1, 0), event()))
    same(await store.get_event(original.id), original, "other room target")
    same(await store.list_events(ROOM), [], "refused change")


async def _index_after_delete(store: ConversationStore) -> None:
    await room(store)
    first = await commit(store, event(key="key"))
    await store.delete_event(ROOM, first.id)
    same((await commit(store, event(1, key="key"))).index, 1, "key released and index retained")


async def _count_after_delete(store: ConversationStore) -> None:
    await room(store)
    await commit(store, event())
    item = await commit(store, event(1))
    await store.delete_event(ROOM, item.id)
    same(await store.get_event_count(ROOM), 1, "actual count")
    read = present(await store.get_room(ROOM), "room")
    same((read.event_count, read.latest_index), (2, 1), "historical counters")


async def _filtered_count(store: ConversationStore) -> None:
    await room(store)
    await commit(store, event())
    await commit(store, event(1, status=EventStatus.BLOCKED))
    same(await store.get_event_count(ROOM), 2, "unfiltered count")
    for blocked in (False, True):
        query = EventFilter(include_blocked=blocked)
        page = await store.list_events(ROOM, event_filter=query)
        same(len(page), 2 if blocked else 1, "blocked visibility")
        same(await store.get_event_count(ROOM, query), len(page), "filtered count")


async def _update_event(store: ConversationStore) -> None:
    await room(store)
    old = await commit(store, event(key="old"))
    edited = old.model_copy(update={"metadata": {"tag": "edited"}, "idempotency_key": "new"})
    same(await store.update_event(edited), edited, "returned event")
    same(await store.get_event(old.id), edited, "stored event")
    same(await store.check_idempotency(ROOM, "old", channel_id="sms"), False, "previous key")
    same(
        await store.get_event_by_idempotency_key(ROOM, "new", channel_id="sms"),
        edited,
        "current key",
    )


async def _missing_event(store: ConversationStore) -> None:
    await room(store)
    await refuses(EventNotFoundError, store.update_event(event()))
    same(await store.get_event_count(ROOM), 0, "no added event")


CHECKS: tuple[Check, ...] = (
    _delivery_results,
    _update_with_change,
    _gone_target,
    _another_target,
    _index_after_delete,
    _count_after_delete,
    _filtered_count,
    _update_event,
    _missing_event,
)
