"""The text of the error a failed check shows, counted before it is written
(:mod:`~roomkit.tools._mcp_check_budget`).

``jsonschema`` writes it with :mod:`pprint`: the failing subschema and the
value, a line for each of their members and items, each indented as deep as
it nests and by the names above it, and each object's and array's own text
written again at each level above it, a string wrapped word by word. That
grows with the depth, the names and the words, past what the value's size
counts. So the text is first written here and counted, the check stopped as
soon as it runs past its budget: each object's, array's and value's text
pprint builds, each piece of the lines it writes, by its length, and each
word of a string it wraps. Then ``jsonschema`` writes it again, as the
message shows it: what a step stands for covers both.
"""

from __future__ import annotations

import io
import pprint
from typing import Any

from roomkit.tools._mcp_check_budget import charge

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


def charge_text(error: Any) -> None:
    """Count the text *error* shows: its message, counted as it was written,
    the subschema it failed and the value, as ``jsonschema`` prints them."""
    printer = _CountedPrinter(width=72, sort_dicts=False, stream=_CountedLines())
    printer.pprint(error.schema)
    printer.pprint(error.instance)
