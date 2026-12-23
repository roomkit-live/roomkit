"""Text the store must refuse without a partial write (RFC §14.3)."""

from __future__ import annotations

from datetime import timedelta
from secrets import token_hex

from roomkit.models.delivery import DeliveryOutcome
from roomkit.models.enums import RoomStatus
from roomkit.models.identity import Identity
from roomkit.models.room import Room
from roomkit.models.task import Observation, Task
from roomkit.models.verification import Verification, VerificationRequest
from roomkit.models.voice_delivery import VoiceDeliveryRecord
from roomkit.store.base import ConversationStore

from ._common import OTHER, ROOM, START, Check, binding, participant, refuses, room, same

_BAD = "bad\x00text"


async def _room_text(store: ConversationStore) -> None:
    initial = await room(store)
    await refuses(ValueError, store.create_room(Room(id=OTHER, organization_id=_BAD)))
    await refuses(
        ValueError, store.update_room(initial.model_copy(update={"metadata": {"x": _BAD}}))
    )
    for status in (RoomStatus.ACTIVE, RoomStatus.CLOSED):
        changed = initial.model_copy(update={"organization_id": _BAD})
        await refuses(
            ValueError,
            store.update_room_if(changed, status=status, paused_at=None, last_activity_at=None),
        )
    for rid in (ROOM, OTHER):
        await refuses(ValueError, store.patch_room_metadata(rid, {"value": _BAD}))
    await refuses(ValueError, store.set_private_state(ROOM, "k", {"v": _BAD}))
    await refuses(ValueError, store.set_private_state(ROOM, _BAD, {}))
    same(await store.get_private_state(ROOM, "k"), None, "invalid private state")
    same(await store.get_room(ROOM), initial, "room after invalid writes")
    same(await store.get_room(OTHER), None, "invalid creation")


async def _member_text(store: ConversationStore) -> None:
    await room(store)
    member = await store.add_participant(participant())
    channel = await store.add_binding(binding())
    owner = await store.create_identity(Identity(id="owner"))
    task = await store.add_task(Task(id="t", room_id=ROOM, title="ok"))
    await refuses(
        ValueError,
        store.add_participant(member.model_copy(update={"id": "new", "display_name": _BAD})),
    )
    await refuses(
        ValueError, store.update_participant(member.model_copy(update={"display_name": _BAD}))
    )
    await refuses(
        ValueError,
        store.add_binding(binding("other").model_copy(update={"metadata": {"value": _BAD}})),
    )
    await refuses(
        ValueError, store.update_binding(channel.model_copy(update={"participant_id": _BAD}))
    )
    await refuses(ValueError, store.create_identity(Identity(id="other", display_name=_BAD)))
    await refuses(ValueError, store.link_address(owner.id, "sms", _BAD))
    await refuses(ValueError, store.add_task(Task(id="new", room_id=ROOM, title=_BAD)))
    await refuses(ValueError, store.update_task(task.model_copy(update={"title": _BAD})))
    await refuses(
        ValueError,
        store.add_observation(Observation(id="o", room_id=ROOM, channel_id="sms", content=_BAD)),
    )
    await refuses(ValueError, store.mark_read(ROOM, "sms", _BAD))
    await refuses(ValueError, store.mark_all_read(ROOM, _BAD))
    same(await store.list_participants(ROOM), [member], "participants")
    same(await store.list_bindings(ROOM), [channel], "bindings")
    same(await store.get_identity(owner.id), owner, "identity")
    same(await store.get_identity("other"), None, "invalid identity")
    same(await store.list_tasks(ROOM), [task], "tasks")
    same(await store.list_observations(ROOM), [], "observations")
    same(await store.list_read_markers(ROOM), {}, "read markers")


async def _verification_text(store: ConversationStore) -> None:
    await room(store)
    await store.create_identity(Identity(id="owner"))
    await refuses(
        ValueError, store.put_verification(Verification(identity_id="owner", method=_BAD))
    )
    request = VerificationRequest(
        id="req",
        identity_id="owner",
        room_id=ROOM,
        channel_id="sms",
        method=_BAD,
        secret_hash=token_hex(32),
        window_start=START,
        created_at=START,
        expires_at=START + timedelta(minutes=1),
        max_attempts=3,
    )
    await refuses(ValueError, store.create_verification_request(request))
    await refuses(ValueError, store.update_verification_request(request))
    same(await store.get_verification("owner"), None, "invalid verification")
    same(await store.get_verification_request("req"), None, "invalid request")


async def _voice_text(store: ConversationStore) -> None:
    await room(store)
    record = VoiceDeliveryRecord(
        room_id=ROOM, channel_id="voice", session_id="s", idempotency_key="k", content_hash="h"
    )
    try:
        await store.get_voice_delivery(ROOM, record.key_hash)
    except NotImplementedError:
        # Voice delivery reservations are an optional store capability.
        return
    invalid = record.model_copy(update={"session_id": _BAD})
    await refuses(ValueError, store.claim_voice_delivery(invalid))
    outcome = DeliveryOutcome(status="failed", reason=_BAD)
    await refuses(
        ValueError, store.complete_voice_delivery(record.model_copy(update={"outcome": outcome}))
    )
    same(await store.get_voice_delivery(ROOM, record.key_hash), None, "invalid delivery")


CHECKS: tuple[Check, ...] = (
    _room_text,
    _member_text,
    _verification_text,
    _voice_text,
)
