"""What an STT vendor sent, read as its protocol says, or refused.

The rules the vendors' protocol modules share
(:mod:`roomkit.voice.stt.meta_protocol`,
:mod:`roomkit.voice.stt.voxtral_protocol`): a body or a frame read as a JSON
object; a value the vendor sent, rendered within bounds for an error; a
transcript that is text, a speaker label that is text or a whole number, and a
list of segments each read whole. Each vendor's module keeps its own error, its
own offsets and its messages' prefix: a refusal is made by the *refuse* it
passes, from the end of the message (``"sent a speaker that is no label:
['A']"``).
"""

from __future__ import annotations

import json
import reprlib
from collections.abc import Callable
from typing import Any

from roomkit.voice.base import SpeakerSegment, speaker_label

Refuse = Callable[[str], Exception]
"""A vendor's error, made from the end of its message."""

# A value of another kind than the protocol's, rendered within bounds for its
# error: on an 8 MB stack, Python 3.14's parser reads a list nested 65,000
# deep, and str() overflows the stack from 52,000; str() of a list 2 million
# long builds megabytes to keep 200 characters.
_BOUNDED = reprlib.Repr(maxlevel=6, maxlist=4, maxdict=4, maxstring=200, maxlong=200, maxother=200)


def json_object(text: str | bytes) -> dict[str, Any] | None:
    """*text* read as a JSON object; ``None`` for anything else, a value
    nested deeper than the parser recurses included."""
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def answer_object(content: bytes, refuse: Refuse) -> dict[str, Any]:
    """A REST answer's body, *content*, as the JSON object it must be.

    Raises:
        Exception: The vendor's error, from *refuse*: it is no JSON object.
    """
    body = json_object(content)
    if body is None:
        start = content[:200].decode("utf-8", "replace")
        raise refuse(f"answered no JSON object: {shown(start)}")
    return body


def shown(value: Any) -> str:
    """A value the vendor sent, as a text of at most 200 characters: a text
    cut, any other value (a number, a list) rendered within bounds, then cut."""
    return (value if isinstance(value, str) else _BOUNDED.repr(value))[:200]


def cut(value: Any) -> str | None:
    """A value the vendor sent, as :func:`shown`; ``None`` as it is."""
    return None if value is None else shown(value)


def transcript(value: Any, refuse: Refuse) -> str:
    """A transcript the vendor sent, as it came; ``""`` for none (missing or
    null). ``0`` or ``false`` is no transcript, not none.

    Raises:
        Exception: The vendor's error, from *refuse*: it is no text (a
            number, a list), and no text can be told from it.
    """
    if value is None:
        return ""
    if not isinstance(value, str):
        raise refuse(f"sent a transcript that is no text: {shown(value)}")
    return value


def label(value: Any, refuse: Refuse, *, unattributed: tuple[str, ...]) -> str | None:
    """A speaker label the vendor sent, as RoomKit carries it (RFC §12.2.3);
    *unattributed*, the vendor's spellings of nobody.

    Raises:
        Exception: The vendor's error, from *refuse*: it is neither text nor
            a whole number (a list, an object), no label can be told from it,
            and the text of one nested deep enough overflows the stack.
    """
    if value is not None and (isinstance(value, bool) or not isinstance(value, str | int)):
        raise refuse(f"sent a speaker that is no label: {shown(value)}")
    return speaker_label(value, unattributed=unattributed)


def segments(
    items: Any,
    read: Callable[[dict[str, Any]], SpeakerSegment],
    refuse: Refuse,
    *,
    noun: str,
) -> list[SpeakerSegment]:
    """The segments an answer lists, each read whole by *read*, those with
    words kept: one without words is dropped only once it is of the documented
    shape. ``None`` is none; *noun* names a segment in the vendor's words.

    Raises:
        Exception: The vendor's error, from *refuse*: *items* is no list, one
            of them no object, or *read* refused a value in it.
    """
    if items is None:
        return []
    if not isinstance(items, list):
        raise refuse(f"sent {noun}s that are no list: {shown(items)}")
    read_items: list[SpeakerSegment] = []
    for item in items:
        if not isinstance(item, dict):
            raise refuse(f"sent a {noun} that is no object: {shown(item)}")
        segment = read(item)
        if segment.text:
            read_items.append(segment)
    return read_items
