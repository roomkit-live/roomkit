"""The characters no store keeps in a record's texts, refused before
anything is written (RFC §14.3, HITL ba05cb9d, A; RMK-2564).

Postgres keeps no U+0000, in a text column or in a JSON document, and no
lone surrogate (U+D800 to U+DFFF), which has no UTF-8 form: it refused an
event holding one in its own words, while the in-memory store and SQLite
kept a U+0000, and kept a lone surrogate in some members and failed on it
in others, in words that showed it. Every store now refuses an event
holding either in any of its texts, a key of one of its maps included, in
the same words: the event's member it sits in and what it is, never the
value. A value a store writes as a text is read as that text: bytes as
their UTF-8 text, an enum member as its value, as their JSON form writes
them. roomkit-rs's texts hold no lone surrogate, which a Rust string
cannot; its stores refuse a U+0000 in these words.

Every other record a store writes is refused alike (RMK-2564): a room, a
participant, a binding, an identity and its address, a verification and
its request, a task, an observation, a read marker, a room's private state
and a voice delivery, named as the record and its member: "a participant's
display_name holds the character U+0000, which a store cannot keep".
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterable, Iterator, Mapping
from enum import Enum
from typing import Any

from pydantic import BaseModel

from roomkit.models.channel import ChannelBinding
from roomkit.models.event import RoomEvent
from roomkit.models.identity import Identity
from roomkit.models.participant import Participant
from roomkit.models.room import Room
from roomkit.models.task import Observation, Task
from roomkit.models.verification import Verification, VerificationRequest
from roomkit.models.voice_delivery import VoiceDeliveryRecord

_NUL = "\x00"
_SURROGATE = re.compile(r"[\ud800-\udfff]")
_PLAIN = (int, float, bool, type(None))


def _unkept_in_text(text: str) -> str | None:
    """What *text* holds that a store cannot keep, U+0000 first; None."""
    if _NUL in text:
        return "the character U+0000"
    if not text.isascii() and _SURROGATE.search(text) is not None:
        return "a lone surrogate"
    return None


def _children(value: object) -> Iterator[object]:
    """What *value* holds: a map's keys and values, a collection's members,
    a model's fields and the members its model keeps beside them, a
    dataclass's fields."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield key
            yield item
    elif isinstance(value, list | tuple | set | frozenset):
        yield from value
    elif isinstance(value, BaseModel):
        yield from value.__dict__.values()
        yield from _children(value.__pydantic_extra__ or {})
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            yield getattr(value, field.name)


def _unkept_in(value: object) -> str | None:
    """What *value* holds at any depth that a store cannot keep, in one of
    its texts or its maps' keys, bytes read as their UTF-8 text and an enum
    member as its value, as the JSON form writes them; None. A value it
    holds twice, or inside itself, is read once."""
    stack: list[object] = [value]
    seen: set[int] = set()
    while stack:
        found = stack.pop()
        if isinstance(found, bytes | bytearray):
            found = bytes(found).decode("utf-8", errors="replace")
        if isinstance(found, str):
            if (what := _unkept_in_text(found)) is not None:
                return what
            continue
        if isinstance(found, Enum):
            stack.append(found.value)
            continue
        if isinstance(found, _PLAIN) or id(found) in seen:
            continue
        seen.add(id(found))
        stack.extend(_children(found))
    return None


def _refusal(where: str, what: str) -> str:
    return f"{where} holds {what}, which a store cannot keep"


def unkept_members(record: str, members: Iterable[tuple[str, object]]) -> str | None:
    """The refusal of a write of *record* (``"a read marker"``) when one of
    its *members*, by name, holds a character no store keeps, naming the
    first that does; None when none does."""
    for member, value in members:
        if (what := _unkept_in(value)) is not None:
            return _refusal(f"{record}'s {member}", what)
    return None


def unkept_text(event: RoomEvent) -> str | None:
    """The refusal of *event* when one of its texts holds a character no
    store keeps, naming its first member, in the model's order, that holds
    one; None when none does."""
    return _unkept_model("an event", event)


def unkept_results(results: dict[str, Any]) -> str | None:
    """The refusal of an event's delivery results a store records when one
    of their texts holds a character no store keeps; None."""
    return unkept_members("an event", [("delivery_results", results)])


# Each record a store writes, by its model, as a refusal names it (RMK-2564),
# a subclass's before its base.
_RECORDS: tuple[tuple[type[BaseModel], str], ...] = (
    (VerificationRequest, "a verification request"),
    (Verification, "a verification"),
    (VoiceDeliveryRecord, "a voice delivery"),
    (Observation, "an observation"),
    (Participant, "a participant"),
    (ChannelBinding, "a binding"),
    (Identity, "an identity"),
    (Task, "a task"),
    (Room, "a room"),
)


def unkept_record(record: BaseModel) -> str | None:
    """The refusal of *record*, any record but an event a store writes, when
    one of its texts holds a character no store keeps, naming the record and
    its first member, in the model's order, that holds one; None when none
    does (RMK-2564)."""
    name = next((name for kind, name in _RECORDS if isinstance(record, kind)), "a record")
    return _unkept_model(name, record)


def unkept_value(where: str, value: object) -> str | None:
    """The refusal of *value*, which *where* names (``"a room's private
    state"``), when one of its texts holds a character no store keeps."""
    if (what := _unkept_in(value)) is not None:
        return _refusal(where, what)
    return None


def _unkept_model(record: str, model: BaseModel) -> str | None:
    """*model*'s members, in the model's order, read as *record*'s."""
    fields = type(model).model_fields
    return unkept_members(record, ((member, getattr(model, member)) for member in fields))
