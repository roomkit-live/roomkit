"""An output schema's patterns, read as JSON Schema writes them (RFC §21.2,
RK-21.2-062): ECMA-262 regular expressions with the u flag, by ``regress``.

``regress`` compiles by recursion, once for each alternative and each
group a pattern nests, and keeps a property escape (``\\p{L}``) as a few
KiB of ranges. A pattern of 80,000 alternatives overflows a thread's stack
and ends the process; one nesting 5,000 groups around named groups takes a
minute to be refused; 64 KiB of ``\\p{L}`` compile to 78 MB. So a pattern
is compiled within limits, the engine's (RK-21.2-062 leaves them to it),
which roomkit-rs keeps alike: at most :data:`NESTED_AT_MOST` groups
nested, :data:`ALTERNATIVES_AT_MOST` ``|`` between alternatives and
:data:`PROPERTIES_AT_MOST` property escapes, counted by one pass over the
pattern before ``regress`` reads it. Within them a compile takes at most
64 KiB of stack, 320 KiB built without optimization. ``regress`` comes
with the ``mcp`` extra: imported where it is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

NESTED_AT_MOST = 32
"""The groups a pattern compiled nests at most."""

ALTERNATIVES_AT_MOST = 256
"""The ``|`` outside a class a pattern compiled writes at most: one fewer
than the alternatives of a disjunction."""

PROPERTIES_AT_MOST = 64
"""The property escapes, ``\\p{…}`` and ``\\P{…}``, a pattern compiled
writes at most, in a class or not."""

_COUNTED = re.compile(r"\\[pP]|\\.|[\[\]|()]", re.DOTALL)
"""What :func:`shape` counts, and what hides it: a property escape, any
other escape, a class's brackets, an alternative, a group's parentheses."""


@dataclass(frozen=True, slots=True)
class Shape:
    """What a pattern writes that its compile grows with."""

    nested: int
    """The groups nested at the deepest, parentheses outside a class."""
    alternatives: int
    """The ``|`` outside a class."""
    properties: int
    """The property escapes, in a class or not."""


class InvalidPatternError(Exception):
    """A pattern a check does not read: *why*, of *pattern*."""

    def __init__(self, pattern: Any, why: str) -> None:
        super().__init__(why)
        self.pattern = pattern
        self.why = why


def ecma_262(pattern: Any) -> Any:
    """*pattern* compiled as JSON Schema writes one: an ECMA-262 regular
    expression with the u flag. Raises :class:`InvalidPatternError` where
    it is none, or where it is past the engine's limits."""
    import regress

    if not isinstance(pattern, str):
        raise InvalidPatternError(pattern, f"a pattern is no string ({type(pattern).__name__})")
    written = shape(pattern)
    if (
        written.nested > NESTED_AT_MOST
        or written.alternatives > ALTERNATIVES_AT_MOST
        or written.properties > PROPERTIES_AT_MOST
    ):
        raise InvalidPatternError(pattern, "a pattern is past what the engine compiles")
    try:
        return regress.Regex(pattern, "u")
    except regress.RegressError as error:
        raise InvalidPatternError(
            pattern, "a pattern is no ECMA-262 regular expression"
        ) from error


def shape(pattern: str) -> Shape:
    """What *pattern* writes that its compile grows with. A class ends at
    its first ``]`` not escaped; a ``)`` with no group open closes none."""
    nested = deepest = alternatives = properties = 0
    in_class = False
    for counted in _COUNTED.finditer(pattern):
        text = counted.group()
        if text in ("\\p", "\\P"):
            properties += 1
        elif text.startswith("\\"):
            continue
        elif in_class:
            in_class = text != "]"
        elif text == "[":
            in_class = True
        elif text == "|":
            alternatives += 1
        elif text == "(":
            nested += 1
            deepest = max(deepest, nested)
        elif text == ")":
            nested = max(nested - 1, 0)
    return Shape(deepest, alternatives, properties)
