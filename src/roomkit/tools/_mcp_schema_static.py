"""The copy of an MCP tool's output schema a result is checked against, where
a ``$ref`` names a ``$dynamicAnchor`` (RFC §21.2, RK-21.2-062).

A reference resolves where it is written, and a ``$ref`` naming a
``$dynamicAnchor`` names that subschema as a plain anchor would: only a
``$dynamicRef`` looks the name up through the dynamic scope. ``referencing``
looks a ``$dynamicAnchor`` up through the dynamic scope whatever keyword names
it, and ``jsonschema`` follows a ``$ref`` and a ``$dynamicRef`` by the same
lookup, in a check and in its gathering of what was evaluated. In the copy,
each such ``$ref`` names the anchor's subschema by its JSON pointer instead,
which resolves to it alone, as roomkit-rs's engine resolves the ``$ref``.
``referencing`` comes with the ``mcp`` extra: imported where it is used.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from typing import Any
from urllib.parse import quote, urldefrag, urljoin

_DYNAMIC = "draft2020-12"
"""The dialect whose anchors may be dynamic."""

_SAFE = "!$&'()*+,;=:@-._~"
"""What a JSON pointer's segment keeps as it is in a URI fragment."""


def names_an_anchor(subschema: dict[str, Any]) -> bool:
    """Whether *subschema*'s ``$ref`` names an anchor, not a JSON pointer."""
    reference = subschema.get("$ref")
    if not isinstance(reference, str):
        return False
    fragment = reference.partition("#")[2]
    return bool(fragment) and not fragment.startswith("/")


def static_copy(
    specification: Any,
    registry: Any,
    schema: Any,
    anchored: Iterable[tuple[str, dict[str, Any]]],
) -> Any | None:
    """A copy of *schema* where each ``$ref`` of the subschemas *anchored*,
    each with the URI of the resource it is in, that names a
    ``$dynamicAnchor`` names its subschema by its JSON pointer; ``None``
    where none does."""
    if specification.name != _DYNAMIC:
        return None
    rewritten: dict[int, str] = {}
    for uri, subschema in anchored:
        pointed = _pointed(registry, urljoin(uri, subschema["$ref"]))
        if pointed is not None:
            rewritten[id(subschema)] = pointed
    if not rewritten:
        return None
    memo: dict[int, Any] = {}
    copied = copy.deepcopy(schema, memo)
    for original, reference in rewritten.items():
        memo[original]["$ref"] = reference
    return copied


def _pointed(registry: Any, uri: str) -> str | None:
    """*uri* written as its document and a JSON pointer, where its fragment
    names a ``$dynamicAnchor``; ``None`` otherwise."""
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
    pointer = _pointer(contents, anchor.resource.contents)
    return None if pointer is None else f"{document}#{pointer}"


def _pointer(root: Any, target: Any) -> str | None:
    """The JSON pointer from *root* to the object *target* is, written for a
    URI fragment; ``None`` where *root* does not hold it."""
    pending: list[tuple[Any, tuple[str, ...]]] = [(root, ())]
    while pending:
        each, path = pending.pop()
        if each is target:
            return "".join(f"/{_segment(step)}" for step in path)
        if isinstance(each, dict):
            pending.extend((value, (*path, str(key))) for key, value in each.items())
        elif isinstance(each, list):
            pending.extend((value, (*path, str(at))) for at, value in enumerate(each))
    return None


def _segment(step: str) -> str:
    return quote(step.replace("~", "~0").replace("/", "~1"), safe=_SAFE)
