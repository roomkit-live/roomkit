"""An event's metadata and its channel data's ``extra`` as every store
writes them: in their JSON form, and refused when a value they hold has
none (RFC §1.4, §5.4, §14.3).

A record's one serialized form is JSON, and a map is a JSON object (RFC
§1.4). ``metadata`` and ``extra`` take any value when a model is built.
SQLite wrote such a value in its JSON form (a datetime as its ISO 8601
text, a set or a tuple as an array, an enum member as its value, an
integer key as a text) where the memory store kept the object and Postgres
failed on it in ``metadata``. Each store now writes their JSON form, so a
read gives the same back from each (HITL 5d0631e8, B).

A value with no faithful JSON form is refused before anything is written:
an object pydantic cannot write, NaN or an infinity at any depth, a model's
or a dataclass's field included, and a key whose JSON form another key of
its map has (``{1: "a", "1": "b"}``), which the form would drop. The
refusal names where the value sits and its type, never the value: a
provider's payload or a secret put there reaches no error and no log.
roomkit-rs's maps hold JSON values alone, so these words are Python's own.

The form is pydantic's, checked by the standard library's writer, both in
native code; the value is walked in Python for its keys, and in full only
to name what a refusal names, so a large map costs a write little.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterator, Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, TypeAdapter
from pydantic_core import PydanticSerializationError

from roomkit.models.event import RoomEvent

# NaN and the infinities kept as such in the form, which the check then
# refuses: pydantic's default writes some of them as null, silently.
_ANY: TypeAdapter[Any] = TypeAdapter(Any, config=ConfigDict(ser_json_inf_nan="constants"))

_PLAIN = (str, int, float, bool, type(None))
_NONE = object()


def _formed(value: object) -> tuple[object, str | None]:
    """*value*'s JSON form and None, or None and what it holds that has
    none, as a refusal names it."""
    try:
        formed = _ANY.dump_python(value, mode="json")
    except PydanticSerializationError:
        return None, _first_unwritable(value)
    try:
        json.dumps(formed, allow_nan=False)
    except ValueError:
        return None, "a non-finite number"
    if (colliding := _first_colliding_key(value)) is not None:
        return None, colliding
    return formed, None


def _children(value: object) -> Iterator[object]:
    """What *value* holds: a map's keys and values, a collection's members,
    a model's or a dataclass's fields."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield key
            yield item
    elif isinstance(value, list | tuple | set | frozenset):
        yield from value
    elif isinstance(value, BaseModel):
        yield from value.__dict__.values()
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            yield getattr(value, field.name)


def _walk(value: object) -> Iterator[object]:
    """*value* and everything it holds, at any depth."""
    yield value
    for child in _children(value):
        yield from _walk(child)


def _first_unwritable(value: object) -> str:
    """The type of the first value *value* holds that pydantic cannot write,
    as a refusal names it."""
    unwritable = value
    for found in _walk(value):
        if next(iter(_children(found)), _NONE) is not _NONE:
            continue
        try:
            _ANY.dump_json(found)
        except PydanticSerializationError:
            unwritable = found
            break
    return f"a value of type {type(unwritable).__name__}"


def _held(value: object) -> Iterator[object]:
    """What *value* holds, as :func:`_children`, a plain value skipped
    quickly: the walk of every key of a large map."""
    stack = [value]
    while stack:
        found = stack.pop()
        if type(found) in _PLAIN:
            continue
        yield found
        stack.extend(_children(found))


def _first_colliding_key(value: object) -> str | None:
    """The first key *value* holds whose JSON form another key of its map
    has, by its type, never its value: the one that is no text, else the
    later of the two."""
    for found in _held(value):
        if not isinstance(found, Mapping) or all(type(key) is str for key in found):
            continue
        seen: dict[str, object] = {}
        for key in found:
            form = next(iter(_ANY.dump_python({key: None}, mode="json")))
            if form in seen:
                odd = seen[form] if isinstance(key, str) else key
                return f"a key of type {type(odd).__name__} that is another key in JSON"
            seen[form] = key
    return None


def json_formed[E: RoomEvent | None](event: E) -> E:
    """*event* with its metadata and its channel data's ``extra`` in their
    JSON form, as a store writes them: an enum member that equals its value
    is written as that value too. Raises ``ValueError``, nothing written,
    when either holds a value with no faithful JSON form, naming where it
    sits and its type, never the value."""
    if event is None:
        return event
    metadata, what = _formed(event.metadata)
    if what is not None:
        raise ValueError(f"an event's metadata holds {what}, which has no JSON form")
    data = event.channel_data
    extra, what = _formed(data.extra)
    if what is not None:
        raise ValueError(f'channel data\'s key "extra" holds {what}, which has no JSON form')
    formed = data.model_copy(update={"extra": extra})
    return event.model_copy(update={"metadata": metadata, "channel_data": formed})
