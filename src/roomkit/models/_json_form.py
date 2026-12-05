"""The values nested in an event's metadata or its channel data's ``extra``
that have no JSON form, which no store writes (RFC §1.4, §5.4, §14.3).

A record's one serialized form is JSON, and a map is a JSON object (RFC
§1.4). ``metadata`` and ``extra`` take any value when a model is built, so
a value JSON cannot write reaches a store's write: the memory store kept
it, SQLite and Postgres failed on it, Postgres's error carrying the value.
Each store's write now refuses it before anything is written, in these
words, which name where it sits and its type, never the value: a
provider's payload or a secret put there reaches no error and no log.
roomkit-rs's maps hold JSON values alone, so these words are Python's own.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from typing import Any

from pydantic import TypeAdapter
from pydantic_core import PydanticSerializationError

from roomkit.models.event import ChannelData, RoomEvent

_ANY: TypeAdapter[Any] = TypeAdapter(Any)


def _leaves(value: object) -> Iterator[object]:
    """Every value *value* holds that is no container, itself included,
    and every key of a map it holds."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield key
            yield from _leaves(item)
    elif isinstance(value, list | tuple | set | frozenset):
        for item in value:
            yield from _leaves(item)
    else:
        yield value


def _without_json_form(value: object) -> str | None:
    """What *value*, a leaf or a key, is when JSON has no form for it, as a
    refusal names it; None when it has one."""
    if value is None or isinstance(value, str | bool | int):
        return None
    if isinstance(value, float):
        return None if math.isfinite(value) else "a non-finite number"
    try:
        _ANY.dump_python(value, mode="json")
    except PydanticSerializationError:
        return f"a value of type {type(value).__name__}"
    return None


def _first_without_json_form(value: object) -> str | None:
    for leaf in _leaves(value):
        if (what := _without_json_form(leaf)) is not None:
            return what
    return None


def without_json_form(event: RoomEvent) -> str | None:
    """The refusal of a value nested in *event*'s metadata or its channel
    data's ``extra`` that has no JSON form, or None when every one has."""
    if (what := _first_without_json_form(event.metadata)) is not None:
        return f"an event's metadata holds {what}, which has no JSON form"
    data = event.channel_data
    if isinstance(data, ChannelData) and (what := _first_without_json_form(data.extra)):
        return f'channel data\'s key "extra" holds {what}, which has no JSON form'
    return None
