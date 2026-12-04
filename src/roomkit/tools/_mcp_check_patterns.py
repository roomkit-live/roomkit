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

_CHECK_RE = types.SimpleNamespace(search=search)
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
    namespace = {**function.__globals__, "re": _CHECK_RE}
    namespace.update((name, _copy(helper)) for name, helper in helpers.items())
    copy = _copy(function, namespace)
    # Where it calls itself, as the gatherings of what was evaluated do.
    namespace[function.__name__] = copy
    return copy


def _copy(
    function: types.FunctionType, namespace: dict[str, Any] | None = None
) -> types.FunctionType:
    """*function*'s code, run in *namespace*, or in its own module's with
    the check's ``re``."""
    copy = types.FunctionType(
        function.__code__,
        {**function.__globals__, "re": _CHECK_RE} if namespace is None else namespace,
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )
    copy.__kwdefaults__ = function.__kwdefaults__
    return copy
