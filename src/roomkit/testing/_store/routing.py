"""Routing by binding, participant and recipient (RFC §10.1)."""

from __future__ import annotations

from datetime import timedelta

from roomkit.models.enums import RoomStatus
from roomkit.models.room import Room
from roomkit.models.store_filter import RoomFilter
from roomkit.store.base import ConversationStore

from ._common import OTHER, ROOM, START, Check, binding, participant, room, same

NUMBER = "+15550100"
IDENTITY = "id_alice"


async def _bound(store: ConversationStore, *names: str | None) -> None:
    for i, name in enumerate(names):
        rid = f"r{i}"
        await store.create_room(Room(id=rid, created_at=START + timedelta(seconds=i)))
        await store.add_binding(binding(room_id=rid).model_copy(update={"participant_id": name}))


async def _newest_binding(store: ConversationStore) -> None:
    await _bound(store, NUMBER, NUMBER, "other")
    same(await store.find_room_id_by_binding("sms", NUMBER), "r1", "newest match")


async def _other_channel(store: ConversationStore) -> None:
    await _bound(store, NUMBER)
    same(await store.find_room_id_by_binding("email", NUMBER), None, "other channel")


async def _filtered_binding(store: ConversationStore) -> None:
    await _bound(store, NUMBER)
    paused = RoomFilter(statuses=[RoomStatus.PAUSED])
    same(
        await store.find_room_id_by_binding("sms", NUMBER, room_filter=paused),
        None,
        "filtered match",
    )


async def _resolved_binding(store: ConversationStore) -> None:
    await _bound(store, IDENTITY)
    same(await store.find_room_id_by_binding("sms", NUMBER), None, "unresolved")
    same(await store.find_room_id_by_binding("sms", NUMBER, IDENTITY), "r0", "resolved")


async def _either_name(store: ConversationStore) -> None:
    await _bound(store, NUMBER, IDENTITY)
    same(await store.find_room_id_by_binding("sms", NUMBER, IDENTITY), "r1", "newer identity")
    same(await store.find_room_id_by_binding("sms", IDENTITY, NUMBER), "r1", "newer address")


async def _member(store: ConversationStore) -> None:
    await room(store)
    await store.add_participant(participant().model_copy(update={"identity_id": IDENTITY}))
    same(await store.find_room_id_by_participant("sms", "jean"), ROOM, "direct participant")
    same(
        await store.find_room_id_by_participant("sms", NUMBER, IDENTITY),
        ROOM,
        "resolved participant",
    )


async def _other_member_channel(store: ConversationStore) -> None:
    await room(store)
    await store.add_participant(participant())
    same(await store.find_room_id_by_participant("email", "jean"), None, "another channel")


async def _identity_on_another_channel(store: ConversationStore) -> None:
    await room(store)
    await store.add_participant(participant().model_copy(update={"identity_id": IDENTITY}))
    same(
        await store.find_room_id_by_participant("email", NUMBER, IDENTITY),
        None,
        "different channel identity",
    )


async def _older_member(store: ConversationStore) -> None:
    await room(store)
    await store.create_room(Room(id=OTHER, created_at=START + timedelta(seconds=1)))
    for rid, channel in [(ROOM, "sms"), (OTHER, "email")]:
        await store.add_participant(participant(rid, channel))
    same(await store.find_room_id_by_participant("sms", "jean"), ROOM, "older matching member")


async def _newest_status(store: ConversationStore) -> None:
    await _bound(store, NUMBER, NUMBER)
    second = await store.get_room("r1")
    if second is None:
        raise AssertionError("missing second room")
    await store.update_room(second.model_copy(update={"status": RoomStatus.PAUSED}))
    same(await store.find_room_id_by_binding("sms", NUMBER), "r1", "any status")
    same(
        await store.find_room_id_by_binding(
            "sms", NUMBER, room_filter=RoomFilter(statuses=[RoomStatus.ACTIVE])
        ),
        "r0",
        "active only",
    )


async def _by_channel(store: ConversationStore) -> None:
    await _bound(store, None, None, None)
    await store.update_binding(binding(room_id="r2").model_copy(update={"group": True}))
    await room(store)
    await store.add_participant(participant())
    same(await store.find_room_ids_by_channel("sms"), ["r0", "r1"], "default limit")
    same(await store.find_room_ids_by_channel("sms", group=True), ["r2"], "group bindings")
    same(await store.find_room_ids_by_channel("sms", limit=3), ["r0", "r1", "r2"], "oldest first")
    same(await store.find_room_ids_by_channel("sms", limit=1), ["r0"], "limited lookup")


async def _recipient_key(store: ConversationStore) -> None:
    await _bound(store, None, None)
    for rid, group in [("r0", False), ("r1", True)]:
        channel = binding(room_id=rid).model_copy(
            update={"metadata": {"phone_number": NUMBER}, "group": group}
        )
        await store.update_binding(channel)
    same(
        await store.find_room_id_by_binding("sms", NUMBER, recipient_key="phone_number"),
        "r0",
        "direct recipient",
    )
    same(await store.find_room_id_by_binding("sms", NUMBER), None, "recipient key required")


CHECKS: tuple[Check, ...] = (
    _newest_binding,
    _other_channel,
    _filtered_binding,
    _resolved_binding,
    _either_name,
    _member,
    _other_member_channel,
    _identity_on_another_channel,
    _older_member,
    _newest_status,
    _by_channel,
    _recipient_key,
)
