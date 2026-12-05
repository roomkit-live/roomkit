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

An instant is written in UTC, one without an offset read as UTC, as a
record's typed instants are, and bytes as their UTF-8 text; bytes that are
no UTF-8 are refused (HITL 511eeb91, C). The RFC's base64 binds a typed
bytes member, which a map is not.

The form is pydantic's, checked by the standard library's writer, both in
native code; the value is walked in Python for its keys and its instants,
and in full only to name what a refusal names, so a large map costs a write
little.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable, Iterator, Mapping
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, TypeAdapter
from pydantic_core import PydanticSerializationError

from roomkit.models._kept_text import unkept_record, unkept_results, unkept_value
from roomkit.models._time import in_utc, in_utc_times
from roomkit.models.channel import ChannelBinding
from roomkit.models.event import (
    CompositeContent,
    EditContent,
    EventContent,
    RichContent,
    RoomEvent,
    SystemContent,
    ToolCallContent,
)
from roomkit.models.identity import Identity
from roomkit.models.participant import Participant
from roomkit.models.room import Room
from roomkit.models.task import Observation, Task

# NaN and the infinities kept as such in the form, which the check then
# refuses: pydantic's default writes some of them as null, silently.
_ANY: TypeAdapter[Any] = TypeAdapter(Any, config=ConfigDict(ser_json_inf_nan="constants"))

_PLAIN = (str, int, float, bool, type(None))
_NONE = object()


def _formed(value: object) -> tuple[object, str | None]:
    """*value*'s JSON form and None, or None and what it holds that has
    none, as a refusal names it."""
    try:
        formed = _ANY.dump_python(_instants_in_utc(value), mode="json")
    except (PydanticSerializationError, UnicodeDecodeError):
        return None, _first_unwritable(value)
    except _NoUtcFormError:
        return None, "a value of type datetime"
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
        except (PydanticSerializationError, UnicodeDecodeError):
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
            written = in_utc(key) if isinstance(key, datetime) else key
            form = next(iter(_ANY.dump_python({written: None}, mode="json")))
            if form in seen:
                odd = seen[form] if isinstance(key, str) else key
                return f"a key of type {type(odd).__name__} that is another key in JSON"
            seen[form] = key
    return None


class _NoUtcFormError(Exception):
    """An instant whose UTC falls outside the years a datetime holds."""


def _instants_in_utc(value: object) -> object:
    """*value* with each instant it holds, at any depth, in UTC
    (:func:`~roomkit.models._time.in_utc`); *value* itself when each already
    is, so a map of instants in UTC is not rebuilt. :class:`_NoUtcFormError` for
    one with no UTC form."""
    if not any(_off_utc(found) for found in _held(value)):
        return value
    return _in_utc_throughout(value)


def _off_utc(found: object) -> bool:
    """Whether *found* is an instant that is not in UTC."""
    return isinstance(found, datetime) and found.tzinfo is not UTC


def _in_utc_throughout(value: object) -> object:
    """*value*, an instant in UTC, or a container or a model holding its
    instants in UTC, of its own kind so that it is written as it would be, a
    dataclass as the map of its fields; itself when nothing in it changes."""
    if isinstance(value, datetime):
        try:
            return in_utc(value)
        except ValueError:
            raise _NoUtcFormError from None
    if isinstance(value, dict):
        keys = [_in_utc_throughout(key) for key in value]
        items = [_in_utc_throughout(item) for item in value.values()]
        if _same(keys, value) and _same(items, value.values()):
            return value
        return dict(zip(keys, items, strict=True))
    if isinstance(value, list | tuple | set | frozenset):
        members = [_in_utc_throughout(member) for member in value]
        if _same(members, value):
            return value
        return tuple(members) if isinstance(value, tuple) else type(value)(members)
    if isinstance(value, BaseModel):
        update = _changed_fields(value.__dict__)
        return value.model_copy(update=update) if update else value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        # Its fields as pydantic writes them, never built again: a
        # dataclass's construction may change what it is handed, or take
        # what it does not keep.
        return _in_utc_throughout(_ANY.dump_python(value, mode="python"))
    return value


def _same(new: Iterable[object], old: Iterable[object]) -> bool:
    """Whether each of *new* is the very object of its rank in *old*."""
    return all(after is before for after, before in zip(new, old, strict=True))


def _changed_fields(fields: Mapping[str, object]) -> dict[str, object]:
    """Each of *fields* whose instants :func:`_in_utc_throughout` changes,
    changed."""
    changed = {name: _in_utc_throughout(item) for name, item in fields.items()}
    return {name: item for name, item in changed.items() if item is not fields[name]}


def _json_formed_as(value: Any, where: str) -> Any:
    """*value*, a member *where* names, in its JSON form; ``ValueError``,
    naming where it sits and its type, never the value, when it holds a
    value with no faithful JSON form."""
    formed, what = _formed(value)
    if what is not None:
        raise ValueError(f"{where} holds {what}, which has no JSON form")
    return formed


# The members of a content that take any value, by its type, and how a
# refusal names each.
FREE_MEMBERS: dict[type[BaseModel], tuple[tuple[str, str], ...]] = {
    ToolCallContent: (
        ("arguments", "a tool call's arguments"),
        ("result", "a tool call's result"),
        ("structured_content", "a tool call's structured_content"),
    ),
    SystemContent: (("data", "a system content's data"),),
    RichContent: (("buttons", "a rich content's buttons"), ("cards", "a rich content's cards")),
}


def _json_formed_content(content: EventContent) -> EventContent:
    """*content* with each member that takes any value in its JSON form, a
    composite's parts and an edit's new content included."""
    if isinstance(content, CompositeContent):
        parts = [_json_formed_content(part) for part in content.parts]
        return content.model_copy(update={"parts": parts})
    if isinstance(content, EditContent):
        return content.model_copy(
            update={"new_content": _json_formed_content(content.new_content)}
        )
    members = FREE_MEMBERS.get(type(content), ())
    if not members:
        return content
    update = {name: _json_formed_as(getattr(content, name), where) for name, where in members}
    return content.model_copy(update=update)


def json_formed_results(results: dict[str, Any]) -> dict[str, Any]:
    """*results*, the outcome of an event's delivery set a store records, in
    its JSON form, refused as :func:`json_formed` refuses, and when one of
    their texts holds U+0000 or a lone surrogate, which no store keeps
    (:func:`~roomkit.models._kept_text.unkept_results`, RFC §14.3)."""
    if (refusal := unkept_results(results)) is not None:
        raise ValueError(refusal)
    return _json_formed_as(results, "an event's delivery_results")


def json_formed[E: RoomEvent | None](event: E) -> E:
    """*event* with each of its members that take any value in their JSON
    form, as a store writes them: its metadata, its channel data's
    ``extra``, its source's ``raw_payload``, its delivery results, and its
    content's (a tool call's arguments, result and structured content, a
    system content's data, a rich content's buttons and cards), an enum
    member that equals its value written as that value too. Raises
    ``ValueError``, nothing written, when one holds a value with no faithful
    JSON form, naming where it sits and its type, never the value. Its
    typed instants are in UTC too (:func:`~roomkit.models._time.in_utc_times`).
    """
    if event is None:
        return event
    event = in_utc_times(event)
    metadata = _json_formed_as(event.metadata, "an event's metadata")
    data = event.channel_data
    extra = _json_formed_as(data.extra, 'channel data\'s key "extra"')
    raw_payload = _json_formed_as(event.source.raw_payload, "an event source's raw_payload")
    content = _json_formed_content(event.content)
    delivery_results = json_formed_results(event.delivery_results)
    return event.model_copy(
        update={
            "metadata": metadata,
            "channel_data": data.model_copy(update={"extra": extra}),
            "source": event.source.model_copy(update={"raw_payload": raw_payload}),
            "content": content,
            "delivery_results": delivery_results,
        }
    )


# The members of each record, an event aside, that a store writes whole and
# that take any value, by their path, and how a refusal names each.
_FREE_MAPS: dict[type[BaseModel], tuple[tuple[str, str], ...]] = {
    Room: (("metadata", "a room's metadata"),),
    Participant: (("metadata", "a participant's metadata"),),
    ChannelBinding: (
        ("metadata", "a binding's metadata"),
        ("capabilities.custom", "a binding's capabilities' key \"custom\""),
    ),
    Task: (("metadata", "a task's metadata"),),
    Observation: (("metadata", "an observation's metadata"),),
    Identity: (("metadata", "an identity's metadata"),),
}


def json_formed_record[M: BaseModel](record: M) -> M:
    """*record*, any but an event, as a store writes it: its typed instants
    in UTC (:func:`~roomkit.models._time.in_utc_times`) and each member that
    takes any value (its metadata, a binding's capabilities' ``custom``) in
    its JSON form, refused as :func:`json_formed` refuses, nothing written
    (RFC §1.4, HITL 511eeb91). A record one of whose texts holds U+0000 or
    a lone surrogate, which no store keeps, is refused by its member
    (:func:`~roomkit.models._kept_text.unkept_record`, RFC §14.3)."""
    if (refusal := unkept_record(record)) is not None:
        raise ValueError(refusal)
    record = in_utc_times(record)
    members = next((free for kind, free in _FREE_MAPS.items() if isinstance(record, kind)), ())
    for path, where in members:
        record = _with_member_formed(record, path.split("."), where)
    return record


def _with_member_formed[M: BaseModel](model: M, path: list[str], where: str) -> M:
    """*model* with its member at *path* in its JSON form, which *where*
    names in a refusal."""
    name, *rest = path
    value = model.__dict__[name]
    formed = _with_member_formed(value, rest, where) if rest else _json_formed_as(value, where)
    return model.model_copy(update={name: formed})


def json_formed_private_state(value: dict[str, Any]) -> dict[str, Any]:
    """*value*, a room's private state a store keeps under a key, in its
    JSON form, refused as :func:`json_formed_record` refuses (RMK-2542)."""
    if (refusal := unkept_value("a room's private state", value)) is not None:
        raise ValueError(refusal)
    return _json_formed_as(value, "a room's private state")


def json_formed_room_metadata(patch: dict[str, Any]) -> dict[str, Any]:
    """*patch*, the keys a write merges into a room's metadata, in its JSON
    form, refused as :func:`json_formed_record` refuses."""
    if (refusal := unkept_value("a room's metadata", patch)) is not None:
        raise ValueError(refusal)
    return _json_formed_as(patch, "a room's metadata")
