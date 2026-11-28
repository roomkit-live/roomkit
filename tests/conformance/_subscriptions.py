"""A room's ephemerals as a subscriber reads them (RFC §8.4, §17.2)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from roomkit.realtime.base import EphemeralEvent, EphemeralEventType
from tests.conformance._calls import read

if TYPE_CHECKING:
    from roomkit import RoomKit
    from tests.conformance._calls import Call
    from tests.conformance._harness import Harness


async def _subscribe_room(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    """The kit's ``subscribe_room``, its callback recording each event it
    reads under the subscriber's name."""
    seen = harness.observed.subscribers.setdefault(spec["subscriber"], [])

    async def record(event: EphemeralEvent) -> None:
        if "types" in spec and event.type.value not in spec["types"]:
            return
        seen.append({"type": event.type.value, "room_id": event.room_id, "user_id": event.user_id})
        if "gate" in spec:
            harness.gates.reach(spec["gate"])
        if "hold_gate" in spec:
            # A slow subscriber: its queue fills while it holds (RFC §8.4).
            await harness.gates.hold(spec["hold_gate"])

    return await kit.subscribe_room(
        spec["room_id"], record, organization_id=spec.get("organization_id")
    )


async def _publish_typing(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    await kit.publish_typing(
        spec["room_id"],
        spec["user_id"],
        spec.get("is_typing", True),
        organization_id=spec.get("organization_id"),
    )


async def _backend_publish(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> None:
    """An ephemeral event published on the kit's realtime backend directly,
    below the kit: it carries no creation mark (README,
    ``realtime_backend.publish_to_room``; RFC §8.4)."""
    kind = read(lambda: EphemeralEventType(spec["type"]))
    named = {"id": spec["id"]} if "id" in spec else {}
    event = EphemeralEvent(
        room_id=spec["room_id"],
        type=kind,
        user_id=spec["user_id"],
        data=dict(spec.get("data", {})),
        **named,
    )
    await kit.realtime.publish_to_room(spec["room_id"], event)


SUBSCRIPTION_CALLS: dict[str, Call] = {
    "subscribe_room": _subscribe_room,
    "publish_typing": _publish_typing,
    "realtime_backend.publish_to_room": _backend_publish,
}
