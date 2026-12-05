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

Every other typed member (the source's, the content's, a composite part's,
the event's own) is checked by reading the event back as its model reads
it, strictly and without the serializer's warnings, which would write the
value; the first member refused is named by its path, in pydantic's words
where they quote nothing of the input (RMK-2530). Rust's types cannot hold
such values either: these words are Python's own too.
"""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Number
from typing import Any, get_args

from pydantic import BaseModel, ValidationError

from roomkit.models.event import ChannelData, EventContent, RoomEvent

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
    return _first_mistyped(event)


# The members that take any value, which no type refuses: left out of the
# check, so that a large map costs it nothing.
_ANY_VALUE: dict[str, Any] = {
    "metadata": True,
    "delivery_results": True,
    "channel_data": {"extra"},
    "source": {"raw_payload"},
}

# The tags of the contents an event's content can be: a refusal's path
# leaves them out (``content.body``, not ``content.text.body``).
_CONTENT_TAGS = frozenset(
    member.model_fields["type"].default for member in get_args(get_args(EventContent)[0])
)

# The kinds of refusal whose words say what the member takes and quote
# nothing of what it holds; any other kind's words may quote the value, so
# the refusal names the kind alone (as a turn's frames do, RMK-2531).
_TELLING_KINDS = frozenset(
    {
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
        "datetime_type",
        "date_type",
        "time_type",
        "decimal_type",
        "none_required",
        "enum",
        "is_instance_of",
        "literal_error",
        "missing",
    }
)


def _first_mistyped(event: RoomEvent) -> str | None:
    """The refusal of *event*'s first typed member that holds what its type
    does not take, by its path, what it takes and the JSON type it holds,
    never its value; None when each takes what it holds.

    The event is read back as its model reads it, strictly, without the
    serializer's warnings, which would write the value: a member an
    assignment set past the model's check is then refused as building the
    model would have refused it."""
    try:
        RoomEvent.model_validate(event.model_dump(warnings=False, exclude=_ANY_VALUE), strict=True)
    except ValidationError as error:
        refused = error.errors(include_url=False, include_context=False, include_input=False)[0]
        path = _path(refused["loc"])
        where = ".".join(str(step) for step in path)
        held = json_type(_at(event, path))
        if refused["type"] in _TELLING_KINDS:
            return f"an event's member {where} is refused: {refused['msg']}, not {held}"
        return f"an event's member {where} is refused ({refused['type']}), not {held}"
    return None


def _path(loc: tuple[int | str, ...]) -> tuple[int | str, ...]:
    """*loc* without the content tags pydantic writes in it."""
    return tuple(
        step
        for index, step in enumerate(loc)
        if not (
            step in _CONTENT_TAGS
            and index > 0
            and (loc[index - 1] in ("content", "new_content") or isinstance(loc[index - 1], int))
        )
    )


def _at(event: RoomEvent, path: tuple[int | str, ...]) -> object:
    """The value *event* holds at *path*, which a refusal types, never shows."""
    found: object = event
    for step in path:
        if isinstance(step, int) and isinstance(found, list | tuple):
            found = found[step] if step < len(found) else None
        elif isinstance(found, Mapping):
            found = found.get(step)
        else:
            found = getattr(found, str(step), None)
    return found
