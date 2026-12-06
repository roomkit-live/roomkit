"""The copy of an MCP tool's output schema a result is checked against, where
a ``$ref`` names a ``$dynamicAnchor`` (RFC §21.2, RK-21.2-062).

A reference resolves where it is written, and a ``$ref`` naming a
``$dynamicAnchor`` names that subschema as a plain anchor would: only a
``$dynamicRef`` looks the name up through the dynamic scope. ``referencing``
looks a ``$dynamicAnchor`` up through the dynamic scope whatever keyword names
it, and ``jsonschema`` follows a ``$ref`` and a ``$dynamicRef`` by the same
lookup, in a check and in its gathering of what was evaluated. In the copy,
each such ``$ref`` names the anchor's subschema by its JSON pointer instead,
which resolves to it alone, as roomkit-rs's engine resolves the ``$ref``,
and shows as the reference written, in the error of a result.
``referencing`` comes with the ``mcp`` extra: imported where it is used.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from typing import Any
from urllib.parse import quote, urldefrag, urljoin

_SAFE = "!$&'()*+,;=:@-._~"
"""What a JSON pointer's segment keeps as it is in a URI fragment."""


class _Pointed(str):
    """A ``$ref`` of the copy: the JSON pointer it resolves by, shown as the
    reference the schema writes, wherever an error's message or subschema
    shows it."""

    written: str

    def __new__(cls, pointed: str, written: str) -> _Pointed:
        reference = super().__new__(cls, pointed)
        reference.written = written
        return reference

    def __repr__(self) -> str:
        return repr(self.written)


def names_an_anchor(subschema: dict[str, Any]) -> bool:
    """Whether *subschema*'s ``$ref`` names an anchor, not a JSON pointer."""
    reference = subschema.get("$ref")
    if not isinstance(reference, str):
        return False
    fragment = reference.partition("#")[2]
    return bool(fragment) and not fragment.startswith("/")


def static_copy(
    registry: Any, schema: Any, anchored: Iterable[tuple[str, dict[str, Any]]]
) -> Any | None:
    """A copy of *schema* where each ``$ref`` of the subschemas *anchored*,
    each with the URI of the resource it is in, that names a
    ``$dynamicAnchor`` names its subschema by its JSON pointer; ``None``
    where none does."""
    parents: dict[int, dict[int, tuple[int, str]]] = {}
    rewritten: dict[int, _Pointed] = {}
    for uri, subschema in anchored:
        written = subschema["$ref"]
        pointed = _pointed(registry, _resolved(uri, written), parents)
        if pointed is not None:
            document, pointer = pointed
            if urljoin(uri, document) != document:
                # Joined to the base again, a relative URI repeats its
                # directory: the document stays named as it is written. Any
                # other is named whole: a gathering resolves what a resource
                # embedded in place writes against the base around it.
                document = written.partition("#")[0]
            rewritten[id(subschema)] = _Pointed(f"{document}#{pointer}", written)
    if not rewritten:
        return None
    memo: dict[int, Any] = {}
    copied = copy.deepcopy(schema, memo)
    for original, reference in rewritten.items():
        memo[original]["$ref"] = reference
    return copied


def _resolved(base: str, reference: str) -> str:
    """*reference* resolved against *base* as ``referencing`` resolves it: a
    fragment against the base as it is, which ``urljoin`` drops where the
    base is a URN."""
    if reference.startswith("#"):
        return urldefrag(base).url + reference
    return urljoin(base, reference)


def _pointed(
    registry: Any, uri: str, parents: dict[int, dict[int, tuple[int, str]]]
) -> tuple[str, str] | None:
    """The document *uri* names, and the JSON pointer there, where its
    fragment names a ``$dynamicAnchor``; ``None`` otherwise. *parents* holds each
    document's index, built once."""
    from referencing.exceptions import Unresolvable
    from referencing.jsonschema import DynamicAnchor

    document, fragment = urldefrag(uri)
    if not fragment or fragment.startswith("/"):
        return None
    try:
        anchor = registry.anchor(document, fragment).value
        contents = registry.contents(document)
    except (Unresolvable, LookupError):
        return None
    if not isinstance(anchor, DynamicAnchor):
        return None
    index = parents.get(id(contents))
    if index is None:
        index = parents[id(contents)] = _parents(contents)
    pointer = _pointer(index, contents, anchor.resource.contents)
    return None if pointer is None else (document, pointer)


def _parents(root: Any) -> dict[int, tuple[int, str]]:
    """Each object and array *root* holds, by its id: the id of the one
    holding it, and the key or index it is held at."""
    index: dict[int, tuple[int, str]] = {}
    pending = [root]
    while pending:
        each = pending.pop()
        steps = each.items() if isinstance(each, dict) else enumerate(each)
        for step, value in steps:
            if isinstance(value, dict | list):
                index[id(value)] = (id(each), str(step))
                pending.append(value)
    return index


def _pointer(parents: dict[int, tuple[int, str]], root: Any, target: Any) -> str | None:
    """The JSON pointer from *root* to the object *target*, written for a URI
    fragment; ``None`` where *root* does not hold it."""
    steps: list[str] = []
    at = id(target)
    while at != id(root):
        if at not in parents:
            return None
        at, step = parents[at]
        steps.append(step)
    return "".join(f"/{_segment(step)}" for step in reversed(steps))


def _segment(step: str) -> str:
    return quote(step.replace("~", "~0").replace("/", "~1"), safe=_SAFE)
