"""The text of the error an invalid result shows, written under a budget of
its own (:mod:`~roomkit.tools._mcp_check_budget`).

``jsonschema`` writes it with :mod:`pprint`: the failing subschema and the
value, a line for each of their members and items, each indented as deep as
it nests and by the names above it, and each object's and array's own text
written again at each level above it, a string wrapped word by word. That
grows with the depth, the names and the words, past what the value's size
counts. So the text is first written here and counted, against a budget the
check's formula gives the same result, stopped as soon as it runs past it:
each object's, array's and value's text pprint builds, each piece of the
lines it writes, by its length, and each word of a string it wraps. Where it
fits, ``jsonschema`` writes it again, as the message shows it: what a step
stands for covers both. Past it, the message is the error's own, which grows
only with what it names. The result is invalid either way: its text never
decides that.
"""

from __future__ import annotations

import io
import pprint
from typing import Any

from roomkit.tools._mcp_check_budget import TooCostlyError, charge, check_budget

BUILT = 4096
"""Characters of the text pprint builds for an object, array or value, in
one step beside the one building it takes."""

PRINTED = 16
"""Characters of the lines pprint writes, in one step beside the one each
piece takes: the time they take, and the text ``jsonschema`` keeps."""


class _CountedPrinter(pprint.PrettyPrinter):
    """``jsonschema``'s printer, each text it builds counted."""

    def format(
        self, object: Any, context: dict[int, int], maxlevels: int, level: int
    ) -> tuple[str, bool, bool]:
        text, readable, recursive = super().format(object, context, maxlevels, level)
        charge(1 + len(text) // BUILT)
        return text, readable, recursive


class _CountedLines(io.StringIO):
    """Where the printer writes its lines: each piece counted, then dropped."""

    def write(self, text: str, /) -> int:
        steps = 1 + len(text) // PRINTED
        if not text.startswith(("\n", ",\n")):
            # Not a line's indent: pprint wraps a string word by word, each
            # word ending where a space, or a space it escapes, is.
            steps += text.count(" ") + text.count("\\")
        charge(steps)
        return len(text)


def shown(error: Any, result: Any) -> str:
    """*error*'s text, as ``jsonschema`` writes it, where writing it fits a
    budget of its own, the check's on *result*; its message alone past it,
    or where the value nests deeper than pprint can write."""
    with check_budget(result):
        try:
            _printed(error)
        except (TooCostlyError, RecursionError):
            return error.message
    return str(error)


def _printed(error: Any) -> None:
    """Write, and count, the subschema *error* failed and its value, as
    ``jsonschema`` prints them beside its message."""
    printer = _CountedPrinter(width=72, sort_dicts=False, stream=_CountedLines())
    printer.pprint(error.schema)
    printer.pprint(error.instance)
