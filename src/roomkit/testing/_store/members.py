"""Bindings and participants (RFC §5.5 and §5.7)."""

from __future__ import annotations

from roomkit.core.exceptions import (
    ParticipantExistsError,
    ParticipantNotFoundError,
    RoomNotFoundError,
)
from roomkit.models.channel import ChannelBinding, RateLimit, RetryPolicy
from roomkit.store.base import ConversationStore

from ._common import OTHER, ROOM, Check, binding, participant, refuses, room, same


async def _binding(store: ConversationStore) -> None:
    await room(store)
    original = binding().model_copy(
        update={
            "rate_limit": RateLimit(max_per_second=2),
            "retry_policy": RetryPolicy(),
            "metadata": {"key": "value"},
        }
    )
    same(await store.add_binding(original), original, "stored binding")
    same(await store.get_binding(ROOM, "sms"), original, "read binding")
    same(await store.binding_exists(ROOM, "sms"), True, "binding exists")
    changed = original.model_copy(update={"rate_limit": None, "retry_policy": None})
    await store.update_binding(changed)
    same(await store.get_binding(ROOM, "sms"), changed, "cleared policies")


async def _replace_in_place(store: ConversationStore) -> None:
    await room(store)
    first = await store.add_binding(binding())
    other = await store.add_binding(binding("web"))
    changed = first.model_copy(update={"muted": True})
    await store.add_binding(changed)
    same(await store.list_bindings(ROOM), [changed, other], "replacement order")


async def _invalid_binding(store: ConversationStore) -> None:
    await room(store)
    # Python validates these bounds before handing a binding to a store.
    for field, value in (
        ("rate_limit", {"max_per_second": 0}),
        ("retry_policy", {"exponential_base": float("nan")}),
        ("capabilities", {"max_buttons": 0}),
    ):
        try:
            ChannelBinding.model_validate({**binding().model_dump(), field: value})
        except ValueError:
            continue
        raise AssertionError(f"invalid {field} accepted")
    invalid = binding().model_copy(update={"metadata": {"value": "cannot\x00store"}})
    await refuses(ValueError, store.add_binding(invalid))
    same(await store.list_bindings(ROOM), [], "invalid binding")


async def _remove(store: ConversationStore) -> None:
    await room(store)
    await store.add_binding(binding())
    same(await store.remove_binding(ROOM, "sms"), True, "binding removed")
    same(await store.remove_binding(ROOM, "sms"), False, "already removed")
    same(await store.remove_binding(OTHER, "sms"), False, "no room")
    same(await store.list_bindings(ROOM), [], "removed bindings")
    same(await store.binding_exists(ROOM, "sms"), False, "binding gone")


async def _missing_binding_room(store: ConversationStore) -> None:
    await refuses(RoomNotFoundError, store.add_binding(binding()))
    await refuses(RoomNotFoundError, store.update_binding(binding()))
    await room(store)
    same(await store.list_bindings(ROOM), [], "orphan binding")


async def _context(store: ConversationStore) -> None:
    original = await room(store)
    channel = await store.add_binding(binding())
    member = await store.add_participant(participant())
    same(await store.load_room_context(ROOM), (original, [channel], [member]), "room context")


async def _absent(store: ConversationStore) -> None:
    same(await store.load_room_context(ROOM), (None, [], []), "missing context")
    same(await store.list_events(ROOM), [], "missing timeline")
    same(await store.get_event_count(ROOM), 0, "missing count")
    same(await store.list_tasks(ROOM), [], "missing tasks")
    same(await store.list_observations(ROOM), [], "missing observations")
    await refuses(RoomNotFoundError, store.add_participant(participant()))


async def _duplicate(store: ConversationStore) -> None:
    await room(store)
    original = await store.add_participant(participant())
    await refuses(
        ParticipantExistsError,
        store.add_participant(original.model_copy(update={"display_name": "Changed"})),
    )
    same(await store.list_participants(ROOM), [original], "original member")


async def _scoped_member(store: ConversationStore) -> None:
    await room(store)
    await room(store, OTHER)
    original = await store.add_participant(participant())
    same(await store.get_participant(ROOM, original.id), original, "member")
    same(await store.get_participant(OTHER, original.id), None, "other room")


async def _update_member(store: ConversationStore) -> None:
    await room(store)
    original = await store.add_participant(participant())
    other = await store.add_participant(participant().model_copy(update={"id": "bob"}))
    changed = original.model_copy(update={"display_name": "J", "metadata": {"lang": "fr"}})
    same(await store.update_participant(changed), changed, "updated member")
    same(await store.list_participants(ROOM), [changed, other], "member order")


async def _unknown_member(store: ConversationStore) -> None:
    await room(store)
    await refuses(ParticipantNotFoundError, store.update_participant(participant()))
    same(await store.list_participants(ROOM), [], "no member added")


async def _delete_member(store: ConversationStore) -> None:
    await room(store)
    original = await store.add_participant(participant())
    await store.delete_participant(ROOM, original.id)
    same(await store.get_participant(ROOM, original.id), None, "deleted member")
    same(await store.list_participants(ROOM), [], "remaining members")


CHECKS: tuple[Check, ...] = (
    _binding,
    _replace_in_place,
    _invalid_binding,
    _remove,
    _missing_binding_room,
    _context,
    _absent,
    _duplicate,
    _scoped_member,
    _update_member,
    _unknown_member,
    _delete_member,
)
