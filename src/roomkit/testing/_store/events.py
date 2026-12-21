"""Event values, conversation windows and idempotency (RFC §8, §13 and §14)."""

from __future__ import annotations

from roomkit.core.exceptions import (
    EventIndexTakenError,
    IdempotencyKeyTakenError,
    RoomNotFoundError,
)
from roomkit.models.enums import EventStatus
from roomkit.models.event import ChannelData, MediaContent, TextContent
from roomkit.store.base import ConversationStore

from ._common import ROOM, Check, change, commit, event, present, refuses, room, same


async def _read_commit(store: ConversationStore) -> None:
    await room(store)
    item = event()
    item.metadata = {"name": "Jean", "items": [1, 2]}
    item.source.participant_id = "sender"
    result = await commit(store, item)
    same(result, item, "committed event")
    same(await store.get_event(result.id), result, "read event")


async def _channel_keys(store: ConversationStore) -> None:
    await room(store)
    item = event()
    item.channel_data = ChannelData.model_validate(
        {"provider": "example", "segments": 2, "extra": {"nested": [1]}}
    )
    await store.add_event(item)
    same(await store.get_event(item.id), item, "typed and custom channel fields")


async def _copy_in(store: ConversationStore) -> None:
    await room(store)
    item = event()
    item.metadata = {"nested": {"number": 1}}
    item.channel_data.extra["list"] = [1]
    original = item.model_copy(deep=True)
    await store.add_event(item)
    item.metadata["nested"]["number"] = 2
    item.channel_data.extra["list"].clear()
    same(await store.get_event(item.id), original, "snapshot of caller data")


async def _assigned_index(store: ConversationStore) -> None:
    await room(store)
    for index in range(3):
        result = await commit(store, event(42 + index))
        same(result.index, index, "assigned event index")
        same(await store.get_event(result.id), result, "read assigned index")


async def _media(store: ConversationStore) -> None:
    await room(store)
    item = event()
    item.content = MediaContent(url="HTTPS://example.org/File", mime_type="image/png")
    await commit(store, item)
    stored = present(await store.get_event(item.id), "media event")
    same(
        stored.content,
        MediaContent(url="https://example.org/File", mime_type="image/png"),
        "URL scheme",
    )


async def _refused_content(store: ConversationStore) -> None:
    await room(store)
    # Constructors enforce URL restrictions before the store is called.
    try:
        MediaContent(url="file:///example", mime_type="image/png")
    except ValueError:
        pass
    else:
        raise AssertionError("file URLs must be refused")
    item = event()
    item.content = TextContent(body="before\x00after")
    await refuses(ValueError, commit(store, item))
    same(await store.get_event_count(ROOM), 0, "no invalid content")


async def _refused_channel_member(store: ConversationStore) -> None:
    await room(store)
    for key, value in [
        ("provider", 1),
        ("external_id", True),
        ("thread_id", {}),
        ("extra", "text"),
    ]:
        item = event()
        item.channel_data = ChannelData().model_copy(update={key: value})
        await refuses(ValueError, store.add_event(item))
        await refuses(ValueError, commit(store, item))
    same(await store.get_event_count(ROOM), 0, "invalid channel fields")


async def _refused_event_text(store: ConversationStore) -> None:
    await room(store)
    invalid = event()
    invalid.metadata = {"key": ["a\x00b"]}
    await refuses(ValueError, store.add_event(invalid))
    await refuses(ValueError, store.add_event_auto_index(ROOM, invalid))
    await refuses(ValueError, commit(store, invalid))
    original = await commit(store, event())
    same(original.index, 0, "first valid index")
    await refuses(ValueError, store.update_event(invalid))
    await refuses(ValueError, store.write_change_target(ROOM, invalid))
    await refuses(ValueError, commit(store, change(1, 0), invalid))
    same(await store.list_events(ROOM), [original], "no invalid update")


async def _refused_delivery_text(store: ConversationStore) -> None:
    await room(store)
    original = await commit(store, event())
    await refuses(
        ValueError, store.record_delivery_results(ROOM, original.id, {"sms": "bad\x00value"})
    )
    same(await store.get_event(original.id), original, "invalid delivery results")


async def _missing_commit(store: ConversationStore) -> None:
    await refuses(RoomNotFoundError, commit(store, event(key="k")))
    await room(store)
    same((await commit(store, event(key="k"))).index, 0, "no key or index reserved")


async def _missing_add(store: ConversationStore) -> None:
    await refuses(RoomNotFoundError, store.add_event(event()))
    await refuses(RoomNotFoundError, store.add_event_auto_index(ROOM, event()))
    await room(store)
    same(await store.list_events(ROOM), [], "no orphan event")


async def _latest_conversation(store: ConversationStore) -> None:
    await room(store)
    for item in [event(), event(1), event(2, status=EventStatus.BLOCKED), change(3, 0)]:
        await store.add_event(item)
    same([e.index for e in await store.get_conversation(ROOM, limit=2)], [1, 2], "latest messages")


async def _forward_conversation(store: ConversationStore) -> None:
    await room(store)
    rows = [await commit(store, event(i)) for i in range(5)]
    same(await store.get_conversation(ROOM), rows, "short conversation")
    same(
        await store.get_conversation(ROOM, after_index=1, limit=2),
        rows[2:4],
        "forward conversation",
    )


async def _key_lookup(store: ConversationStore) -> None:
    await room(store)
    stored = await commit(store, event(key="k"))
    for channel, found in [("sms", True), (None, True), ("other", False)]:
        same(await store.check_idempotency(ROOM, "k", channel_id=channel), found, "key scope")
        same(
            await store.get_event_by_idempotency_key(ROOM, "k", channel_id=channel),
            stored if found else None,
            "record by key",
        )


async def _duplicate_commit(store: ConversationStore) -> None:
    await room(store)
    first = await commit(store, event(key="k"))
    await refuses(IdempotencyKeyTakenError, commit(store, event(1, key="k")))
    same(await store.list_events(ROOM), [first], "refused commit")
    other = event(2, key="k")
    other.source.channel_id = "other"
    same((await commit(store, other)).index, 1, "other channel may reuse key")


async def _duplicate_add(store: ConversationStore) -> None:
    await room(store)
    first = await store.add_event(event(key="k"))
    await refuses(IdempotencyKeyTakenError, store.add_event(event(1, key="k")))
    await refuses(IdempotencyKeyTakenError, store.add_event_auto_index(ROOM, event(2, key="k")))
    same(await store.list_events(ROOM), [first], "duplicate key on add")
    same((await commit(store, event(3))).index, 1, "next index after duplicate")


async def _occupied_index(store: ConversationStore) -> None:
    await room(store)
    first = await store.add_event(event())
    await refuses(
        EventIndexTakenError, store.add_event(event(1, key="new").model_copy(update={"index": 0}))
    )
    same(await store.list_events(ROOM), [first], "occupied index")
    same((await commit(store, event(2, key="new"))).index, 1, "key reusable")


async def _count_added(store: ConversationStore) -> None:
    await room(store)
    await store.add_event(event())
    await store.add_event_auto_index(ROOM, event(1))
    same(await store.get_event_count(ROOM), 2, "added rows")


async def _blank_key(store: ConversationStore) -> None:
    await room(store)
    item = await commit(store, event(key="   "))
    same(present(await store.get_event(item.id), "event").idempotency_key, None, "blank key")
    same(
        await store.get_event_by_idempotency_key(ROOM, "   ", channel_id=None),
        None,
        "blank key lookup",
    )


CHECKS: tuple[Check, ...] = (
    _read_commit,
    _channel_keys,
    _copy_in,
    _assigned_index,
    _media,
    _refused_content,
    _refused_channel_member,
    _refused_event_text,
    _refused_delivery_text,
    _missing_commit,
    _missing_add,
    _latest_conversation,
    _forward_conversation,
    _key_lookup,
    _duplicate_commit,
    _duplicate_add,
    _occupied_index,
    _count_added,
    _blank_key,
)
