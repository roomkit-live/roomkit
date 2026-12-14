"""What checking a result against an MCP tool's output schema may cost (RFC §21.2).

A server writes both the schema and the result, and some schemas make the
check exponential: subschemas that each apply the next one twice, a cycle
the engine goes round, a meta-schema that lands back in the schema. So the
engine counts its own work as it checks, in steps, and stops at once past
:data:`BASE` steps plus :data:`PER` for each value the result holds (its
members' and items' values, not their names), never past :data:`CAP`. What
counts, each weighed so that a step is about a microsecond of the engine's
work:

- a subschema applied to a value, its validator built, with each of its
  members, a keyword no validator knows included;
- a keyword applied to a value, plus the work it does inside: each entry of
  its own it walks (``allOf``'s branches, ``properties``' names, ``required``),
  each member or item of the value it walks (``items``, ``contains``,
  ``propertyNames``, ``additionalProperties``, ``patternProperties`` once per
  pattern), a reference's lookup and, to an anchor's name, each entry of
  the dynamic scope it walks, the values ``enum`` and ``const`` compare, the
  comparisons ``uniqueItems`` makes, and each error it writes, by the length
  of its message;
- each pattern a check searches, compiled once per check as an ECMA-262
  regular expression (:mod:`~roomkit.tools._mcp_ecma_regex`), and each
  search, by the length of the string it scans;
- in ``unevaluatedProperties`` and ``unevaluatedItems``, each subschema
  their gathering of what was evaluated visits, with the work it does there
  on the value's members or items, and each verdict it reads or the check
  keeps for it (:mod:`~roomkit.tools._mcp_check_verdicts`).

The text of the error an invalid result shows is written under a budget of
its own, the same (:mod:`~roomkit.tools._mcp_check_text`).

A value's size is one, plus its members' and items' sizes, plus one for every
:data:`CHARS` characters of a string or a member's name.

The count rides on ``jsonschema``'s own extension points
(:mod:`~roomkit.tools._mcp_counted_validator`), and
``unevaluatedProperties`` and ``unevaluatedItems`` are roomkit's own
(:mod:`~roomkit.tools._mcp_check_unevaluated`). roomkit-rs counts with its
own engine: the two agree far from the budget, not near it (RK-21.2-062).
"""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Generator
from typing import Any

from roomkit.tools._mcp_ecma_regex import ecma_262, shape

BASE = 50_000
"""What any check may spend, in steps."""

PER = 500
"""What each value of the result adds to what its check may spend."""

CAP = 5_000_000
"""What no check may spend past, whatever the result holds."""

CHARS = 64
"""How many characters of a string, or of a member's name, count as one."""

# What a step stands for: about a microsecond of CPython's work, so that a
# budget spent takes about as long whatever spends it.
SCANNED = 8
"""Entries of a keyword's own array or object walked in one step."""
WALKED = 4
"""Members or items of the value walked in one step, beside the subschema
each is applied to, counted on its own."""
MATCHED = 2
"""Patterns matched against a member's name in one step."""
SHOWN = 8
"""Of the size of what an error shows, written in one step."""
WRITTEN = 4
"""The steps an error takes to be written, beside one for each level it is
passed up."""
MESSAGE = 256
"""Characters of an error's message written in one step: past the 4 MiB a
message may hold, a single error's stays under :data:`BASE`, so a result
that fails once never fails on its message's length."""
APPLIED = 2
"""The steps a subschema applied to a value takes, its validator built."""
LOOKUP = 3
"""The steps a reference's lookup takes, and each step of its pointer."""
SCOPED = 6
"""The steps a dynamic reference's lookup takes at each entry of the dynamic
scope it walks, an anchor looked up there."""
COMPILED = 16
"""The steps compiling a pattern takes, beside one for each of its characters
and :data:`PROPERTY` for each property escape."""
PROPERTY = 256
"""The steps compiling a property escape (``\\p{L}``) takes: it keeps a few
KiB of ranges, as some 200 characters of a pattern do."""
SEARCHED = 256
"""Characters of a string a pattern's search scans in one step."""

KEPT_AT_MOST = 350_000
"""How many verdicts a check keeps at most, about 100 MB: one that kept them
all held 300 MB more before its budget stopped it (RMK-2616)."""


class TooCostlyError(Exception):
    """A check past its budget, stopped where it was."""


class Verdicts:
    """The verdicts a check keeps, the most recent: between half
    :data:`KEPT_AT_MOST` and all of it. A gathering reads the verdicts of the
    subschemas applied in place to its value, kept just before it, so it
    finds them unless what they applied to the value's members passes half
    the bound; it then applies them again, and counts it."""

    __slots__ = ("_older", "_recent")

    def __init__(self) -> None:
        self._recent: dict[Any, bool] = {}
        self._older: dict[Any, bool] = {}

    def get(self, key: Any) -> bool | None:
        verdict = self._recent.get(key)
        return self._older.get(key) if verdict is None else verdict

    def __setitem__(self, key: Any, verdict: bool) -> None:
        if len(self._recent) >= KEPT_AT_MOST // 2:
            self._older, self._recent = self._recent, {}
        self._recent[key] = verdict


class Budget:
    """The steps a check may spend and has spent, the sizes of the values it
    measured, the result's, alive as long as the check, the patterns it
    compiled, and, where its schema gathers, the verdicts it keeps."""

    __slots__ = ("limit", "patterns", "sizes", "spent", "verdicts")

    def __init__(self, limit: int, gathers: bool = False) -> None:
        self.limit = limit
        self.spent = 0
        self.sizes: dict[int, int] = {}
        self.patterns: dict[str, Any] = {}
        self.verdicts = Verdicts() if gathers else None

    def charge(self, steps: int) -> None:
        self.spent += steps
        if self.spent > self.limit:
            raise TooCostlyError

    def size(self, value: Any) -> int:
        """The size of *value*: each object and array measured once."""
        if isinstance(value, str):
            return 1 + len(value) // CHARS
        if not isinstance(value, dict | list):
            return 1
        known = self.sizes.get(id(value))
        if known is None:
            known = self._measure(value)
        return known

    def _measure(self, value: dict[str, Any] | list[Any]) -> int:
        """Measure *value* and every object and array it holds, children
        first, without recursion: a result may nest as deep as a message
        allows."""
        pending: list[tuple[Any, bool]] = [(value, False)]
        while pending:
            each, children_known = pending.pop()
            if id(each) in self.sizes:
                continue
            held = list(each.values()) if isinstance(each, dict) else each
            if not children_known:
                pending.append((each, True))
                pending.extend((child, False) for child in held if isinstance(child, dict | list))
                continue
            size = 1 + sum(self.size(child) for child in held)
            if isinstance(each, dict):
                size += sum(len(name) for name in each) // CHARS
            self.sizes[id(each)] = size
        return self.sizes[id(value)]

    def compiled(self, pattern: Any) -> Any:
        """*pattern*, compiled at its first search in the check, then kept."""
        if not isinstance(pattern, str):
            # In a part no meta-schema checks: read as a pattern that is none.
            return ecma_262(pattern)
        compiled = self.patterns.get(pattern)
        if compiled is None:
            self.charge(COMPILED + len(pattern) + PROPERTY * shape(pattern).properties)
            compiled = self.patterns[pattern] = ecma_262(pattern)
        return compiled


_BUDGET: contextvars.ContextVar[Budget | None] = contextvars.ContextVar(
    "roomkit_mcp_check_budget", default=None
)


@contextlib.contextmanager
def check_budget(result: Any, gathers: bool = False) -> Generator[int]:
    """Count the steps of a check of *result* run within: past its budget, a
    counted validator raises :class:`TooCostlyError`. *gathers* where the
    schema does, for the check to keep its verdicts. Gives the budget."""
    budget = Budget(min(BASE + PER * values(result), CAP), gathers)
    token = _BUDGET.set(budget)
    try:
        yield budget.limit
    finally:
        _BUDGET.reset(token)


def current() -> Budget | None:
    """The budget of the check running, if any."""
    return _BUDGET.get()


def charge(steps: int) -> None:
    budget = _BUDGET.get()
    if budget is not None:
        budget.charge(steps)


def search(pattern: Any, string: str) -> Any:
    """``re.search``, as a check searches a schema's pattern: *pattern* read
    as ECMA-262, its match in *string* or ``None``."""
    budget = _BUDGET.get()
    if budget is None:
        return ecma_262(pattern).find(string)
    budget.charge(len(string) // SEARCHED)
    return budget.compiled(pattern).find(string)


def charge_refused(value: Any) -> None:
    """The error a ``false`` subschema writes, showing *value*."""
    budget = _BUDGET.get()
    if budget is not None:
        budget.charge(WRITTEN + budget.size(value) // SHOWN)


def values(value: Any) -> int:
    """How many values *value* holds, itself included: its members' and
    items' values, not their names."""
    count = 0
    pending = [value]
    while pending:
        each = pending.pop()
        count += 1
        if isinstance(each, dict):
            pending.extend(each.values())
        elif isinstance(each, list):
            pending.extend(each)
    return count
