"""The keywords and gatherings that search a schema's patterns, as a counted
check runs them (:mod:`~roomkit.tools._mcp_counted_validator`).

``jsonschema`` searches each pattern with ``re.search``, and ``re`` keeps the
last 512 patterns it compiled: a schema with more, searched in turn, has each
compiled again at each search. So each function of ``jsonschema`` that
searches a pattern, or calls one of its module's functions that does, runs
as a copy here, the same code, whose ``re`` is the check's: each pattern
compiled once per check, its compiling counted
(:meth:`~roomkit.tools._mcp_check_budget.Budget.compiled`).
"""

from __future__ import annotations

import types
from collections.abc import Callable
from typing import Any

from roomkit.tools._mcp_check_budget import search
from roomkit.tools._mcp_check_copy import copied

_SEARCHING = {"re": types.SimpleNamespace(search=search)}
"""``re``, as the copies see it: ``search`` is all ``jsonschema`` calls."""


def searching_once(function: Callable[..., Any]) -> Callable[..., Any]:
    """*function*, a copy of it searching with the check's patterns where it
    searches with ``re``, itself or through a function of its module it
    calls; *function* itself where neither does."""
    if not isinstance(function, types.FunctionType):
        return function
    names = function.__code__.co_names
    helpers = {
        name: helper
        for name in names
        if isinstance(helper := function.__globals__.get(name), types.FunctionType)
        and helper is not function
        and "re" in helper.__code__.co_names
    }
    if "re" not in names and not helpers:
        return function
    copies = {name: copied(helper, _SEARCHING) for name, helper in helpers.items()}
    return copied(function, {**_SEARCHING, **copies})
