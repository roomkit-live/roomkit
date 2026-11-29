"""The store's voice delivery calls a scenario names (RFC §14.1, §22.1).

roomkit-specs ``conformance/README.md`` ("Calls on the store"):
``store.get_voice_delivery`` reads the reservation of a keyed voice
injection's identity, whose key the runner makes as the implementation does
(:attr:`VoiceDeliveryRecord.key_hash`); ``store.claim_voice_delivery`` and
``store.complete_voice_delivery`` take a record, a template completed with a
fresh ``attempt_id`` and a ``created_at`` of now when it leaves them out. A
session a ``realtime.start`` named stands for its id in both.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from roomkit import RoomNotFoundError, VoiceDeliveryRecord
from tests.conformance._calls import read
from tests.conformance._voice_synthesis import UnsupportedError

if TYPE_CHECKING:
    from roomkit.store.base import ConversationStore
    from tests.conformance._harness import Harness

_IDENTITY = ("room_id", "channel_id", "session_id", "idempotency_key")
# What roomkit's stores raise for a claim in a room they do not hold.
_NO_ROOM = "Room does not exist"

VOICE_DELIVERY_ARGUMENTS: dict[str, set[str]] = {
    "store.get_voice_delivery": set(_IDENTITY),
    "store.claim_voice_delivery": {"record"},
    "store.complete_voice_delivery": {"record"},
}


def _record(template: Mapping[str, Any], harness: Harness) -> VoiceDeliveryRecord:
    fields = dict(template)
    if isinstance(fields.get("session_id"), str):
        fields["session_id"] = harness.realtime_session_id(fields["session_id"])
    return read(lambda: VoiceDeliveryRecord.model_validate(fields))


async def voice_delivery_call(
    store: ConversationStore, harness: Harness, spec: Mapping[str, Any]
) -> Any:
    """The voice delivery operation *spec* names, made on *store*; a store
    without that capability refuses it as unsupported, and a claim for a
    room the store lacks names no room (README, Errors: ``not_supported``,
    ``room_not_found``). The store's other refusals, of a record its claim
    or its completion does not take, are its ``ValueError``, the call's
    ``invalid_argument``."""
    try:
        return await _operation(store, harness, spec)
    except NotImplementedError as error:
        raise UnsupportedError(str(error)) from error
    except ValueError as error:
        if str(error) == _NO_ROOM:
            raise RoomNotFoundError(str(error)) from error
        raise


async def _operation(store: ConversationStore, harness: Harness, spec: Mapping[str, Any]) -> Any:
    if spec["call"] == "store.get_voice_delivery":
        identity = {name: spec[name] for name in _IDENTITY}
        # The key of the identity alone: a record's content plays no part in it.
        key = _record({**identity, "content_hash": ""}, harness).key_hash
        return await store.get_voice_delivery(spec["room_id"], key)
    record = _record(spec["record"], harness)
    if spec["call"] == "store.claim_voice_delivery":
        return await store.claim_voice_delivery(record)
    return await store.complete_voice_delivery(record)
