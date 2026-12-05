"""What a store refuses, and how its refusal is checked for the value
(RFC §14.3, RMK-2542, RMK-2570).

A text no UTF-8 holds, a lone surrogate, and a JSON text Postgres's JSONB
cannot hold, a NUL, given to each door of a store: a record's write, delete
and read. :func:`refused_writes` and :func:`refused_reads` name each door
and Postgres's words for its refusal; :func:`seed` stores what they reach.
"""

from __future__ import annotations

import traceback
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from roomkit.models.channel import ChannelBinding
from roomkit.models.delivery import DeliveryOutcome
from roomkit.models.enums import ChannelType
from roomkit.models.identity import Identity
from roomkit.models.participant import Participant
from roomkit.models.room import Room
from roomkit.models.task import Observation, Task
from roomkit.models.verification import Verification, VerificationRequest
from roomkit.models.voice_delivery import VoiceDeliveryRecord
from roomkit.store.base import ConversationStore
from roomkit.turns._error_codec import error_record
from tests.conftest import make_event

# A text asyncpg's client cannot encode, a lone surrogate, and a JSON text
# Postgres's JSONB cannot hold, a NUL: each refusal of a record's write quoted
# the value, in the client's words or in the server's context (RMK-2542).
WITHHELD = "s3cr3t-token"
LONE = WITHHELD + chr(0xD800)
NUL = WITHHELD + chr(0)


def verification_request(room_id: str, **fields: Any) -> VerificationRequest:
    """A verification request of *room_id*, *fields* in place of its own."""
    now = datetime.now(UTC)
    given: dict[str, Any] = {
        "id": uuid4().hex,
        "identity_id": "i1",
        "room_id": room_id,
        "channel_id": "sms",
        "method": "otp",
        "secret_hash": "h",
        "window_start": now,
        "created_at": now,
        "expires_at": now + timedelta(minutes=5),
        "max_attempts": 3,
    }
    return VerificationRequest(**{**given, **fields})


def refused_writes(
    store: Any, room_id: str
) -> dict[str, tuple[Callable[[], Awaitable[Any]], str]]:
    """Each record write given a value Postgres refuses, a record's deletes
    and the read of an identity by an address included, and what the
    refusal says. The room *room_id* holds participant ``p1``, binding
    ``c1`` and task ``<room_id>-t1``; identity ``<room_id>-held`` is
    stored."""

    async def held_room() -> Room:
        room = await store.get_room(room_id)
        assert room is not None
        return room

    async def update_room() -> Any:
        room = await held_room()
        return await store.update_room(room.model_copy(update={"organization_id": LONE}))

    async def update_room_if() -> Any:
        room = await held_room()
        return await store.update_room_if(
            room.model_copy(update={"metadata": {"v": NUL}}),
            status=room.status,
            paused_at=room.paused_at,
            last_activity_at=room.timers.last_activity_at,
        )

    async def update_participant() -> Any:
        held = await store.get_participant(room_id, "p1")
        return await store.update_participant(held.model_copy(update={"metadata": {"v": NUL}}))

    async def update_binding() -> Any:
        held = await store.get_binding(room_id, "c1")
        return await store.update_binding(held.model_copy(update={"metadata": {"v": NUL}}))

    async def update_task() -> Any:
        held = await store.get_task(f"{room_id}-t1")
        return await store.update_task(held.model_copy(update={"metadata": {"v": NUL}}))

    refused = "holds a value the database refuses"
    sms = ChannelType.SMS
    return {
        "create_room": (
            lambda: store.create_room(Room(id=uuid4().hex, organization_id=LONE)),
            f"a room's organization_id {refused} (22000)",
        ),
        "update_room": (update_room, f"a room's organization_id {refused} (22000)"),
        "update_room_if": (update_room_if, f"a room {refused} (22P05)"),
        "patch_room_metadata": (
            lambda: store.patch_room_metadata(room_id, {"v": NUL}),
            f"a room {refused} (22P05)",
        ),
        "set_private_state": (
            lambda: store.set_private_state(room_id, "k", {"v": NUL}),
            f"a room's private state {refused} (22P05)",
        ),
        "add_participant": (
            lambda: store.add_participant(
                Participant(id="p2", room_id=room_id, channel_id="sms", display_name=LONE)
            ),
            f"a participant's display_name {refused} (22000)",
        ),
        "update_participant": (update_participant, f"a participant {refused} (22P05)"),
        "add_binding": (
            lambda: store.add_binding(
                ChannelBinding(
                    room_id=room_id, channel_id="c2", channel_type=sms, participant_id=LONE
                )
            ),
            f"a binding's participant_id {refused} (22000)",
        ),
        "update_binding": (update_binding, f"a binding {refused} (22P05)"),
        "create_identity": (
            lambda: store.create_identity(Identity(id=f"{room_id}-i", display_name=LONE)),
            f"an identity's display_name {refused} (22000)",
        ),
        "put_verification": (
            lambda: store.put_verification(
                Verification(identity_id=f"{room_id}-i", organization_id=LONE)
            ),
            f"a verification's organization_id {refused} (22000)",
        ),
        "put_verification's record": (
            lambda: store.put_verification(Verification(identity_id=f"{room_id}-i", method=NUL)),
            f"a verification {refused} (22P05)",
        ),
        "create_verification_request": (
            lambda: store.create_verification_request(
                verification_request(room_id, organization_id=LONE)
            ),
            f"a verification request's organization_id {refused} (22000)",
        ),
        "update_verification_request": (
            lambda: store.update_verification_request(verification_request(room_id, method=NUL)),
            f"a verification request {refused} (22P05)",
        ),
        "add_task": (
            lambda: store.add_task(Task(id=f"{room_id}-t2", room_id=room_id, title=LONE)),
            f"a task's title {refused} (22000)",
        ),
        "update_task": (update_task, f"a task {refused} (22P05)"),
        "add_observation": (
            lambda: store.add_observation(
                Observation(id=f"{room_id}-o", room_id=room_id, channel_id="c1", content=LONE)
            ),
            f"an observation's content {refused} (22000)",
        ),
        # A sender's address, its phone number or its email.
        "link_address": (
            lambda: store.link_address(f"{room_id}-held", "sms", LONE),
            f"an identity {refused} (22000)",
        ),
        "link_address's NUL": (
            lambda: store.link_address(f"{room_id}-held", "sms", NUL),
            f"an identity {refused} (22021)",
        ),
        "unlink_address": (
            lambda: store.unlink_address(f"{room_id}-held", "sms", LONE),
            f"an identity {refused} (22000)",
        ),
        "resolve_identity": (
            lambda: store.resolve_identity("sms", LONE),
            f"an identity's address {refused} (22000)",
        ),
        "mark_read": (
            lambda: store.mark_read(room_id, "c1", LONE),
            f"a read marker's event_id {refused} (22000)",
        ),
        "mark_all_read": (
            lambda: store.mark_all_read(room_id, LONE),
            f"a read marker's channel_id {refused} (22000)",
        ),
        "delete_room": (lambda: store.delete_room(LONE), f"a room's id {refused} (22000)"),
        "delete_participant": (
            lambda: store.delete_participant(room_id, LONE),
            f"a participant's id {refused} (22000)",
        ),
        "remove_binding": (
            lambda: store.remove_binding(room_id, LONE),
            f"a binding's channel_id {refused} (22000)",
        ),
    }


def refused_reads(store: Any, room_id: str) -> dict[str, tuple[Callable[[], Awaitable[Any]], str]]:
    """Each read, and each write the record of its own does not name, given
    a text Postgres's driver refuses: a room's id, a channel's, an event's,
    a provider's message id an inbound message is checked by, and what the
    refusal says (RMK-2542)."""
    refused = "holds a value the database refuses (22000)"

    def voice(**fields: Any) -> VoiceDeliveryRecord:
        given = {
            "room_id": room_id,
            "channel_id": "voice",
            "session_id": "s",
            "idempotency_key": "k",
            "content_hash": "h",
        }
        return VoiceDeliveryRecord(**{**given, **fields})

    rows: dict[str, tuple[Callable[[], Awaitable[Any]], str]] = {
        "get_room": (lambda: store.get_room(LONE), "a room"),
        "room_exists": (lambda: store.room_exists(LONE), "a room"),
        "get_delivered_index": (lambda: store.get_delivered_index(LONE), "a room"),
        "advance_delivered_index": (lambda: store.advance_delivered_index(LONE, 1), "a room"),
        "find_rooms": (lambda: store.find_rooms(organization_id=LONE), "a room"),
        "find_latest_room": (lambda: store.find_latest_room(LONE), "a room"),
        "find_room_id_by_binding": (
            lambda: store.find_room_id_by_binding(LONE, "p1"),
            "a room",
        ),
        "find_room_id_by_participant": (
            lambda: store.find_room_id_by_participant("sms", "p1", identity_id=LONE),
            "a room",
        ),
        # The sender's address, hashed into its own record's id before the
        # query (own_record_id), on the path routing every inbound message.
        "find_room_id_by_participant's sender": (
            lambda: store.find_room_id_by_participant("sms", LONE),
            "a room",
        ),
        "find_room_ids_by_channel": (lambda: store.find_room_ids_by_channel(LONE), "a room"),
        "find_room_id_by_channel": (lambda: store.find_room_id_by_channel(LONE), "a room"),
        "load_room_context": (lambda: store.load_room_context(LONE), "a room"),
        "get_private_state": (
            lambda: store.get_private_state(room_id, LONE),
            "a room's private state",
        ),
        "binding_exists": (lambda: store.binding_exists(room_id, LONE), "a binding"),
        "get_binding": (lambda: store.get_binding(room_id, LONE), "a binding"),
        "list_bindings": (lambda: store.list_bindings(LONE), "a binding"),
        "get_participant": (lambda: store.get_participant(room_id, LONE), "a participant"),
        "list_participants": (lambda: store.list_participants(LONE), "a participant"),
        "get_event": (lambda: store.get_event(LONE), "an event"),
        "list_events": (lambda: store.list_events(LONE), "an event"),
        "get_thread_summaries": (
            lambda: store.get_thread_summaries(room_id, [LONE]),
            "an event",
        ),
        # A provider's message id, which each inbound message is checked by.
        "check_idempotency": (
            lambda: store.check_idempotency(room_id, LONE, channel_id="sms"),
            "an event",
        ),
        "get_event_by_idempotency_key": (
            lambda: store.get_event_by_idempotency_key(room_id, LONE, channel_id="sms"),
            "an event",
        ),
        "get_event_count": (lambda: store.get_event_count(LONE), "an event"),
        "delete_event": (lambda: store.delete_event(room_id, LONE), "an event"),
        "commit_event's room": (
            lambda: store.commit_event(LONE, make_event(room_id=room_id)),
            "an event",
        ),
        "add_event_auto_index's room": (
            lambda: store.add_event_auto_index(LONE, make_event(room_id=room_id)),
            "an event",
        ),
        "get_unread_count": (lambda: store.get_unread_count(room_id, LONE), "a read marker"),
        "list_read_markers": (lambda: store.list_read_markers(LONE), "a read marker"),
        "get_identity": (lambda: store.get_identity(LONE), "an identity"),
        "get_verification": (lambda: store.get_verification(LONE), "a verification"),
        "get_verification_request": (
            lambda: store.get_verification_request(LONE),
            "a verification request",
        ),
        "get_task": (lambda: store.get_task(LONE), "a task"),
        "list_tasks": (lambda: store.list_tasks(LONE), "a task"),
        "list_observations": (lambda: store.list_observations(LONE), "an observation"),
        "get_voice_delivery": (
            lambda: store.get_voice_delivery(room_id, LONE),
            "a voice delivery",
        ),
        "claim_voice_delivery": (
            lambda: store.claim_voice_delivery(voice(session_id=LONE)),
            "a voice delivery",
        ),
        "complete_voice_delivery": (
            lambda: store.complete_voice_delivery(
                voice(room_id=LONE, outcome=DeliveryOutcome(status="unknown"))
            ),
            "a voice delivery",
        ),
    }
    return {door: (read, f"{record} {refused}") for door, (read, record) in rows.items()}


# The records a refusal names, the longest first: "a verification request"
# before "a verification".
RECORDS = (
    "a room's private state",
    "a verification request",
    "a voice delivery",
    "an observation",
    "a read marker",
    "a verification",
    "a participant",
    "an identity",
    "a binding",
    "an event",
    "a task",
    "a room",
)


def record_of(said: str) -> str:
    """The record Postgres's words *said* name, without their column."""
    return next(record for record in RECORDS if said.startswith(record))


async def seed(store: ConversationStore) -> str:
    """A room holding participant ``p1``, binding ``c1`` and task
    ``<room>-t1``, and identity ``<room>-held``: what the doors reach.
    Returns the room's id."""
    room = await store.create_room(Room(id=uuid4().hex))
    await store.add_participant(Participant(id="p1", room_id=room.id, channel_id="sms"))
    await store.add_binding(
        ChannelBinding(room_id=room.id, channel_id="c1", channel_type=ChannelType.SMS)
    )
    await store.add_task(Task(id=f"{room.id}-t1", room_id=room.id, title="t1"))
    await store.create_identity(Identity(id=f"{room.id}-held"))
    return room.id


def quotes_the_value(error: BaseException) -> bool:
    """Whether anything of :data:`WITHHELD` shows where an error is read:
    its traceback, its ``repr`` (a log's ``%r``), its arguments (an error
    tracker) or its record for the turn backend."""
    seen = (
        "".join(traceback.format_exception(error)),
        repr(error),
        repr(error.args),
        repr(error_record(error)),
    )
    return any(WITHHELD in text for text in seen)
