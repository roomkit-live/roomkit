"""Timestamps in the serialized form (RFC §1.4): aware, and in UTC."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel


def in_utc(value: datetime) -> datetime:
    """*value* in UTC. A value without an offset is read as UTC: the
    serialized form never writes one, and a reader MAY read it so."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


UtcDatetime = Annotated[datetime, AfterValidator(in_utc)]
"""A ``datetime`` field of a record: whatever offset it was given, it holds
the same instant in UTC."""


def in_utc_times[M: BaseModel](record: M) -> M:
    """*record* with each instant a field holds, a nested record's included,
    in UTC (:func:`in_utc`), as a store writes it (RFC §1.4): one set past
    the record's check, by an assignment or a ``model_copy``, kept the
    offset it was given, or none (HITL 511eeb91). *record* itself when each
    already is."""
    update: dict[str, Any] = {}
    for name, value in record.__dict__.items():
        if isinstance(value, datetime):
            if value.tzinfo is not UTC:
                update[name] = in_utc(value)
        elif isinstance(value, BaseModel):
            nested = in_utc_times(value)
            if nested is not value:
                update[name] = nested
    return record.model_copy(update=update) if update else record
