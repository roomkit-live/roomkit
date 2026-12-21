"""Validation and normalization for external conversation stores.

Apply these functions before serialization and persist the returned value.
They raise ValueError before a lossy write, without including the value in
the diagnostic. Validate all inputs of a commit before making any changes.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel

from roomkit.models import ChannelBinding, RoomEvent
from roomkit.models._json_form import (
    json_formed,
    json_formed_private_state,
    json_formed_record,
    json_formed_results,
    json_formed_room_metadata,
)
from roomkit.store.base import refuse_unkept, refuse_unwritable

__all__ = [
    "binding",
    "delivery_results",
    "event",
    "private_state",
    "record",
    "room_metadata",
    "texts",
]


def event[E: RoomEvent | None](event: E) -> E:
    """Check an event or optional change target and return its storage form."""
    refuse_unwritable(event)
    return json_formed(event)


def record[M: BaseModel](record: M) -> M:
    """Normalize a non-event record's timestamps and free-form fields."""
    return json_formed_record(record)


def binding(binding: ChannelBinding) -> ChannelBinding:
    """Return a binding with its custom capabilities in JSON form."""
    return record(binding)


def texts(record: str, members: Mapping[str, object]) -> None:
    """Check text fields written outside a record, such as read marker IDs."""
    refuse_unkept(record, **members)


def private_state(room_id: str, key: str, value: dict[str, Any] | None) -> dict[str, Any] | None:
    """Check the room and key even on deletion and normalize a replacement."""
    refuse_unkept("a room's private state", room_id=room_id, key=key)
    return None if value is None else json_formed_private_state(value)


def room_metadata(patch: dict[str, Any]) -> dict[str, Any]:
    """Return the JSON form of a room metadata patch."""
    return json_formed_room_metadata(patch)


def delivery_results(results: dict[str, Any]) -> dict[str, Any]:
    """Return the JSON form of the delivery results of an event."""
    return json_formed_results(results)
