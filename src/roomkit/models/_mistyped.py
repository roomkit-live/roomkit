"""The members of an event an assignment can leave holding a type they do
not take, and the refusal that names one (RFC §5.4, §14.3).

A model checks its members when it is built. An assignment after that is
unchecked, since no stored model sets ``validate_assignment``: so
``event.channel_data.thread_id = 5`` is accepted. A store's write, and a
hook's result, refuse such an event as its model would have refused it
when built. The refusal names the member, what it takes and the JSON type
it got, never the value: a provider's payload or a secret put there
reaches no error and no log. Its words are roomkit-rs's, whose stores and
hook results refuse the same channel data members.

The channel data itself is refused when an assignment replaced it with
anything but a ``ChannelData``, a dict whose members are well typed
included, which the stores read three ways. Rust's types cannot hold such
a value, so these words are Python's own.
"""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Number

from pydantic import BaseModel

from roomkit.models.event import ChannelData, RoomEvent

_TEXT_OR_NULL = "a text or null"
_OBJECT = "an object"

# ChannelData's members, in the order they are written, and what each takes.
_CHANNEL_DATA_MEMBERS = (
    ("provider", _TEXT_OR_NULL),
    ("external_id", _TEXT_OR_NULL),
    ("thread_id", _TEXT_OR_NULL),
    ("extra", _OBJECT),
)


# The kinds of validation error whose words say what a member takes and quote
# nothing of what it holds, each checked; another kind's words may quote the
# value (a UUID's character, a tag, a mapping's own error, a custom
# validator's words), so a refusal names that kind alone: a turn's frames
# (RMK-2531) and a store's refusal of a member set past its check.
TELLING_KINDS = frozenset(
    {
        "missing",
        "extra_forbidden",
        "none_required",
        "string_type",
        "int_type",
        "float_type",
        "bool_type",
        "bytes_type",
        "dict_type",
        "list_type",
        "tuple_type",
        "set_type",
        "frozen_set_type",
        "model_type",
        "model_attributes_type",
        "datetime_type",
        "date_type",
        "time_type",
        "time_delta_type",
        "decimal_type",
        "int_parsing",
        "int_from_float",
        "float_parsing",
        "bool_parsing",
        "decimal_parsing",
        "datetime_parsing",
        "date_parsing",
        "time_parsing",
        "time_delta_parsing",
        "date_from_datetime_parsing",
        "datetime_from_date_parsing",
        "url_parsing",
        "greater_than",
        "greater_than_equal",
        "less_than",
        "less_than_equal",
        "too_short",
        "too_long",
        "string_too_short",
        "string_too_long",
        "enum",
        "literal_error",
        "is_instance_of",
    }
)


def json_type(value: object) -> str:
    """The JSON type *value* is written as, as a refusal names it; the
    Python type for a value JSON has no type for."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "a boolean"
    if isinstance(value, Number):
        return "a number"
    if isinstance(value, str):
        return "a text"
    if isinstance(value, Mapping | BaseModel):
        return "an object"
    if isinstance(value, list | tuple | set | frozenset):
        return "an array"
    return _of_type(value)


def _of_type(value: object) -> str:
    """*value*'s Python type, as a refusal names it: null for None."""
    if value is None:
        return "null"
    return f"a value of type {type(value).__name__}"


def _takes(what: str, value: object) -> bool:
    if what == _OBJECT:
        return isinstance(value, dict)
    return value is None or isinstance(value, str)


def mistyped_member(event: RoomEvent) -> str | None:
    """The refusal of *event*'s first member that holds a type it does not
    take, or None when each takes what it holds."""
    data = event.channel_data
    if not isinstance(data, ChannelData):
        return f"an event's channel_data takes a ChannelData, not {_of_type(data)}"
    for name, takes in _CHANNEL_DATA_MEMBERS:
        value = getattr(data, name)
        if not _takes(takes, value):
            return (
                f"channel data's key \"{name}\" is its member's, which takes {takes},"
                f" not {json_type(value)}"
            )
    if not _takes(_OBJECT, event.metadata):
        return f"an event's metadata takes an object, not {json_type(event.metadata)}"
    participant_id = event.source.participant_id
    if not _takes(_TEXT_OR_NULL, participant_id):
        return (
            "an event source's participant_id takes a text or null,"
            f" not {json_type(participant_id)}"
        )
    return None
