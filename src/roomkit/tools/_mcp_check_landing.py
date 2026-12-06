"""Where a 2019-09 ``$recursiveRef`` lands, as an MCP tool's output schema is
read and as a result is checked against it (RFC §21.2, RK-21.2-062).

Where the resource ``#`` names declares ``$recursiveAnchor: true``, the
reference lands on the outermost resource of its dynamic scope declaring it
too, past the resources that do not (2019-09 §8.2.4.2.2), as roomkit-rs's
engine lands it. ``referencing``'s ``lookup_recursive_ref`` stops at the
first resource that does not declare it instead. So each function of
``jsonschema`` that calls it, the ``$recursiveRef`` keyword and the 2019-09
gatherings of what was evaluated, runs as a copy whose
``lookup_recursive_ref`` is :func:`landed`.
"""

from __future__ import annotations

import types
from collections.abc import Callable
from typing import Any

from roomkit.tools._mcp_check_copy import copied

_LOOKUP = "lookup_recursive_ref"
"""The name ``jsonschema``'s 2019-09 keywords call ``referencing``'s landing by."""


def landed(resolver: Any) -> Any:
    """What a ``$recursiveRef`` resolved with *resolver* applies: its
    resource's root, or, where that root declares ``$recursiveAnchor:
    true``, the outermost resource of the dynamic scope declaring it."""
    resolved = resolver.lookup("#")
    if not _anchored(resolved.contents):
        return resolved
    # Innermost first: the last anchored is the outermost.
    for uri, _ in resolver.dynamic_scope():
        # Each is held at the URI the scope names it by. Looked up as a
        # reference, a root's relative one would be joined to the base of
        # the resource writing the $recursiveRef, and name another resource.
        each = resolver._evolve(base_uri=uri).lookup("#")
        if _anchored(each.contents):
            resolved = each
    return resolved


def landing_as_specified(function: Callable[..., Any]) -> Callable[..., Any]:
    """*function*, a copy of it whose ``lookup_recursive_ref`` is
    :func:`landed` where it calls it; *function* itself where it does not."""
    if not isinstance(function, types.FunctionType) or _LOOKUP not in function.__code__.co_names:
        return function
    return copied(function, {_LOOKUP: landed})


def _anchored(contents: Any) -> bool:
    return isinstance(contents, dict) and contents.get("$recursiveAnchor") is True
