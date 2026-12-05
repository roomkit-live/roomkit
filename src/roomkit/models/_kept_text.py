"""The characters no store keeps in an event's texts, refused before
anything is written (RFC §14.3, HITL ba05cb9d, A).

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
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterator, Mapping
from enum import Enum
from typing import Any

from pydantic import BaseModel

from roomkit.models.event import RoomEvent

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


def _refusal(member: str, what: str) -> str:
    return f"an event's {member} holds {what}, which a store cannot keep"


def unkept_text(event: RoomEvent) -> str | None:
    """The refusal of *event* when one of its texts holds a character no
    store keeps, naming its first member, in the model's order, that holds
    one; None when none does."""
    for member in type(event).model_fields:
        if (what := _unkept_in(getattr(event, member))) is not None:
            return _refusal(member, what)
    return None


def unkept_results(results: dict[str, Any]) -> str | None:
    """The refusal of an event's delivery results a store records when one
    of their texts holds a character no store keeps; None."""
    if (what := _unkept_in(results)) is not None:
        return _refusal("delivery_results", what)
    return None
