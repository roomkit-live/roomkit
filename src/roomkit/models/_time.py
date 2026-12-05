"""Timestamps in the serialized form (RFC §1.4): aware, and in UTC."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel


def in_utc(value: datetime) -> datetime:
    """*value* in UTC, itself when it already is. A value without an offset
    is read as UTC: the serialized form never writes one, and a reader MAY
    read it so. ``ValueError`` for one whose UTC falls outside the years a
    datetime holds (1 to 9999), which has no form."""
    if value.tzinfo is UTC:
        return value
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    try:
        return value.astimezone(UTC)
    except OverflowError:
        raise ValueError("an instant whose UTC falls outside the years 1 to 9999") from None


UtcDatetime = Annotated[datetime, AfterValidator(in_utc)]
"""A ``datetime`` field of a record: whatever offset it was given, it holds
the same instant in UTC."""


def in_utc_times[M: BaseModel](record: M) -> M:
    """*record* with each instant a field holds, a nested record's included,
    in UTC (:func:`in_utc`), as a store writes it (RFC §1.4): one set past
    the record's check, by an assignment or a ``model_copy``, kept the
    offset it was given, or none (HITL 511eeb91). *record* itself when each
    already is. ``ValueError`` naming the field when one has no UTC form
    (:func:`in_utc`)."""
    return _in_utc_times(record, type(record).__name__)


def _in_utc_times[M: BaseModel](record: M, path: str) -> M:
    """:func:`in_utc_times` of *record*, which *path* names."""
    update: dict[str, Any] = {}
    for name, value in record.__dict__.items():
        if isinstance(value, datetime):
            if value.tzinfo is not UTC:
                update[name] = _in_utc_at(value, f"{path}.{name}")
        elif isinstance(value, BaseModel):
            nested = _in_utc_times(value, f"{path}.{name}")
            if nested is not value:
                update[name] = nested
    return record.model_copy(update=update) if update else record


def _in_utc_at(value: datetime, where: str) -> datetime:
    """:func:`in_utc` of *value*, which sits at *where*; its refusal names
    the field and the type, never the value."""
    try:
        return in_utc(value)
    except ValueError:
        raise ValueError(
            f"{where} holds a value of type datetime, which has no JSON form"
        ) from None
