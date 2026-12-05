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

from roomkit.models._json_form import FREE_MEMBERS
from roomkit.models.event import (
    ChannelData,
    CompositeContent,
    EditContent,
    EventContent,
    EventSource,
    RichContent,
    RoomEvent,
    SystemContent,
    ToolCallContent,
)

_TEXT_OR_NULL = "a text or null"
_OBJECT = "an object"
_OBJECT_OR_NULL = "an object or null"
_OBJECTS = "an array of objects"

# The container each member that takes any value takes, by its content's
# type: the strict read leaves the member out whole, so its container is
# checked here, its contents taking anything (RMK-2530).
_FREE_CONTAINERS: dict[type[BaseModel], tuple[tuple[str, str], ...]] = {
    ToolCallContent: (("arguments", _OBJECT), ("structured_content", _OBJECT_OR_NULL)),
    SystemContent: (("data", _OBJECT),),
    RichContent: (("buttons", _OBJECTS), ("cards", _OBJECTS)),
}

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
    if what == _OBJECT_OR_NULL:
        return value is None or isinstance(value, dict)
    if what == _OBJECTS:
        return isinstance(value, list)
    return value is None or isinstance(value, str)


def mistyped_member(event: RoomEvent) -> str | None:
    """The refusal of *event*'s first member that holds a type it does not
    take, or None when each takes what it holds."""
    data = event.channel_data
    if not isinstance(data, ChannelData):
        return f"an event's channel_data takes a ChannelData, not {_of_type(data)}"
    if (refusal := _first_unmodelled(event)) is not None:
        return refusal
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
    return _first_free_container(event) or _first_mistyped(event)


def _first_free_container(event: RoomEvent) -> str | None:
    """The refusal of a member that takes any value whose container is not
    the one it takes (an object, or an array of objects), its contents
    unread; None when each holds its container."""
    raw_payload = event.source.raw_payload
    if not _takes(_OBJECT, raw_payload):
        return f"an event source's raw_payload takes an object, not {json_type(raw_payload)}"
    if not _takes(_OBJECT, event.delivery_results):
        return (
            f"an event's delivery_results takes an object, not {json_type(event.delivery_results)}"
        )
    return _free_container_of(event.content, "content")


def _free_container_of(content: object, path: str) -> str | None:
    """The refusal of a container of *content*, at *path*, or of a content
    it holds (a composite's part, an edit's new content)."""
    for name, takes in _FREE_CONTAINERS.get(type(content), ()):
        value = getattr(content, name)
        if not _takes(takes, value):
            return f"an event's member {path}.{name} takes {takes}, not {json_type(value)}"
        if takes == _OBJECTS:
            for index, item in enumerate(value):
                if not _takes(_OBJECT, item):
                    where = f"{path}.{name}.{index}"
                    return f"an event's member {where} takes an object, not {json_type(item)}"
    if isinstance(content, CompositeContent) and isinstance(content.parts, list):
        for index, part in enumerate(content.parts):
            if (refusal := _free_container_of(part, f"{path}.parts.{index}")) is not None:
                return refusal
    if isinstance(content, EditContent):
        return _free_container_of(content.new_content, f"{path}.new_content")
    return None


# The members that take any value, which no type refuses: left out of the
# check, so that a large map costs it nothing.
_ANY_VALUE: dict[str, Any] = {
    "metadata": True,
    "delivery_results": True,
    "channel_data": {"extra"},
    "source": {"raw_payload"},
}

# The contents an event's content can be, and their tags, which a
# refusal's path leaves out (``content.body``, not ``content.text.body``).
_CONTENTS: tuple[type[BaseModel], ...] = get_args(get_args(EventContent)[0])
_CONTENT_TAGS = frozenset(member.model_fields["type"].default for member in _CONTENTS)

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


def _first_unmodelled(event: RoomEvent) -> str | None:
    """The refusal of a member of *event* that takes a model and holds
    anything else, which a strict read of the event's dump would take for
    that model (a dict where its content goes), or None."""
    if not isinstance(event.source, EventSource):
        return f"an event's source takes an EventSource, not {_of_type(event.source)}"
    return _unmodelled_content(event.content, "content")


def _unmodelled_content(content: object, path: str) -> str | None:
    """The refusal of *content*, at *path*, or of a content it holds (a
    composite's part, an edit's new content), when it is no content."""
    if not isinstance(content, _CONTENTS):
        if path == "content":
            return f"an event's content takes a content, not {_of_type(content)}"
        return f"an event's member {path} takes a content, not {_of_type(content)}"
    if isinstance(content, CompositeContent) and isinstance(content.parts, list):
        for index, part in enumerate(content.parts):
            if (refusal := _unmodelled_content(part, f"{path}.parts.{index}")) is not None:
                return refusal
    if isinstance(content, EditContent):
        return _unmodelled_content(content.new_content, f"{path}.new_content")
    return None


def _free_of(content: object) -> dict[Any, Any]:
    """What a content's dump leaves out of the check: its members that take
    any value, its parts' and its new content's too."""
    left_out: dict[Any, Any] = dict.fromkeys(
        (name for name, _ in FREE_MEMBERS.get(type(content), ())), True
    )
    if isinstance(content, CompositeContent) and isinstance(content.parts, list):
        left_out["parts"] = {index: _free_of(part) for index, part in enumerate(content.parts)}
    if isinstance(content, EditContent):
        left_out["new_content"] = _free_of(content.new_content)
    return left_out


def _first_mistyped(event: RoomEvent) -> str | None:
    """The refusal of *event*'s first typed member that holds what its type
    does not take, by its path, what it takes and the JSON type it holds,
    never its value; None when each takes what it holds.

    The event is read back as its model reads it, strictly, without the
    serializer's warnings, which would write the value: a member an
    assignment set past the model's check is then refused as building the
    model would have refused it."""
    try:
        left_out = {**_ANY_VALUE, "content": _free_of(event.content)}
        RoomEvent.model_validate(event.model_dump(warnings=False, exclude=left_out), strict=True)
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
