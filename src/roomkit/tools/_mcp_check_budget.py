"""What checking a result against an MCP tool's output schema may cost (RFC §21.2).

A server writes both the schema and the result, and some schemas make the
check exponential: subschemas that each apply the next one twice, a cycle
the engine goes round, a meta-schema that lands back in the schema. So the
engine counts its own work as it checks, in steps, and stops at once past
:data:`BASE` steps plus :data:`PER` for each value the result holds (its
members' and items' values, not their names). What counts, each weighed
so that a step is about a microsecond of the engine's work:

- a subschema applied to a value, its validator built;
- a keyword applied to a value, plus the work it does inside: each entry of
  its own it walks (``allOf``'s branches, ``properties``' names, ``required``),
  each member or item of the value it walks (``items``, ``contains``,
  ``propertyNames``, ``additionalProperties``, ``patternProperties`` once per
  pattern), a reference's lookup, the values ``enum`` and ``const`` compare,
  the comparisons ``uniqueItems`` makes, and each error it writes, with the
  size of what the error shows;
- in ``unevaluatedProperties`` and ``unevaluatedItems``, each subschema
  their gathering of what was evaluated visits, with the work it does there
  on the value's members or items.

A value's size is one, plus its members' and items' sizes, plus one for every
:data:`CHARS` characters of a string or a member's name.

The count rides on ``jsonschema``'s own extension points
(:mod:`~roomkit.tools._mcp_counted_validator`), and
``unevaluatedProperties`` and ``unevaluatedItems`` are jsonschema 4.26's
own, testing what was evaluated in a set rather than a list
(:mod:`~roomkit.tools._mcp_check_unevaluated`). roomkit-rs counts with its
own engine: the two agree far from the budget, not near it (RK-21.2-062).
"""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Generator
from typing import Any

BASE = 50_000
"""What any check may spend, in steps."""

PER = 25
"""What each value of the result adds to what its check may spend."""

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
"""The steps an error takes to be written, then passed up to the check."""
APPLIED = 2
"""The steps a subschema applied to a value takes, its validator built."""
LOOKUP = 3
"""The steps a reference's lookup takes, and each step of its pointer."""


class TooCostlyError(Exception):
    """A check past its budget, stopped where it was."""


class Budget:
    """The steps a check may spend and has spent, and the sizes of the
    values it measured: the result's, alive as long as the check."""

    __slots__ = ("limit", "sizes", "spent")

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.spent = 0
        self.sizes: dict[int, int] = {}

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


_BUDGET: contextvars.ContextVar[Budget | None] = contextvars.ContextVar(
    "roomkit_mcp_check_budget", default=None
)


@contextlib.contextmanager
def check_budget(result: Any) -> Generator[int]:
    """Count the steps of a check of *result* run within: past its budget, a
    counted validator raises :class:`TooCostlyError`. Gives the budget."""
    budget = Budget(BASE + PER * values(result))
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


def charge_shown(value: Any) -> None:
    """The error a ``false`` subschema writes, showing *value*."""
    budget = _BUDGET.get()
    if budget is not None:
        budget.charge(budget.size(value) // SHOWN)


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
