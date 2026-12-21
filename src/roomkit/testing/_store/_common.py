"""Shared data for the public store contract. Use ordinary model constructors."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta

from roomkit.models.channel import ChannelBinding
from roomkit.models.enums import ChannelType, EventStatus, EventType
from roomkit.models.event import DeleteContent, EditContent, EventSource, RoomEvent, TextContent
from roomkit.models.participant import Participant
from roomkit.models.room import Room
from roomkit.store.base import ConversationStore

Check = Callable[[ConversationStore], Awaitable[None]]
ROOM = "room_1"
OTHER = "room_2"
START = datetime(2024, 1, 1, tzinfo=UTC)


def same(actual: object, expected: object, what: str) -> None:
    if actual != expected:
        raise AssertionError(f"{what}: read {actual!r}, expected {expected!r}")


def present[T](value: T | None, what: str) -> T:
    if value is None:
        raise AssertionError(f"missing {what}")
    return value


async def refuses(error: type[Exception], write: Awaitable[object]) -> None:
    try:
        await write
    except error:
        return
    raise AssertionError(f"expected {error.__name__} but the operation succeeded")


async def room(store: ConversationStore, room_id: str = ROOM) -> Room:
    return await store.create_room(Room(id=room_id, created_at=START))


def binding(channel: str = "sms", room_id: str = ROOM) -> ChannelBinding:
    return ChannelBinding(room_id=room_id, channel_id=channel, channel_type=ChannelType.SMS)


def participant(room_id: str = ROOM, channel: str = "sms") -> Participant:
    return Participant(id="jean", room_id=room_id, channel_id=channel, display_name="Jean")


def event(
    index: int = 0,
    *,
    key: str | None = None,
    parent: int | None = None,
    room_id: str = ROOM,
    status: EventStatus = EventStatus.DELIVERED,
) -> RoomEvent:
    return RoomEvent(
        id=f"evt_{index}",
        room_id=room_id,
        index=index,
        status=status,
        source=EventSource(channel_id="sms", channel_type=ChannelType.SMS),
        content=TextContent(body="hi"),
        idempotency_key=key,
        created_at=START + timedelta(seconds=index),
        parent_event_id=None if parent is None else f"evt_{parent}",
    )


def change(index: int, target: int, *, delete: bool = False) -> RoomEvent:
    target_id = f"evt_{target}"
    if delete:
        return event(index).model_copy(
            update={"type": EventType.DELETE, "content": DeleteContent(target_event_id=target_id)}
        )
    return event(index).model_copy(
        update={
            "type": EventType.EDIT,
            "content": EditContent(
                target_event_id=target_id, new_content=TextContent(body="corrected")
            ),
        }
    )


async def commit(
    store: ConversationStore, item: RoomEvent, target: RoomEvent | None = None
) -> RoomEvent:
    return await store.commit_event(ROOM, item, target=target, activity=False)
