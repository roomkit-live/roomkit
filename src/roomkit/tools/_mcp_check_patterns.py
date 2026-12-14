"""The keywords that search a schema's patterns, as a counted check runs them
(:mod:`~roomkit.tools._mcp_counted_validator`).

``jsonschema`` searches each pattern with ``re.search``: Python's syntax,
not the ECMA-262 JSON Schema writes patterns in, and ``re`` keeps the last
512 patterns it compiled, so a schema with more, searched in turn, has each
compiled again at each search. So each function of ``jsonschema`` that
searches a pattern, or calls one of its module's functions that does, runs
as a copy here, the same code, whose ``re`` is the check's: each pattern
read as ECMA-262 and compiled once per check, its compiling counted
(:meth:`~roomkit.tools._mcp_check_budget.Budget.compiled`). The one that
joins the names of ``patternProperties`` with ``|`` into one pattern runs
as roomkit's, which searches each apart (:func:`_additional_properties`).
"""

from __future__ import annotations

import types
from collections.abc import Callable
from typing import Any

from roomkit.tools._mcp_check_budget import search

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
    copies = {
        name: _OWN.get((helper.__module__, name)) or _copied(helper, _SEARCHING)
        for name, helper in helpers.items()
    }
    return _copied(function, {**_SEARCHING, **copies})


def _additional_properties(instance: Any, schema: Any) -> Any:
    """``jsonschema``'s ``find_additional_properties``, each name of
    ``patternProperties`` searched apart. Joined with ``|``, a back reference
    of one would name a group of another, which ECMA-262 matches empty
    (``(a)\\1|(b)\\1`` finds ``b``, neither alone does), and the names'
    alternatives would add up past the engine's limits."""
    properties = schema.get("properties", {})
    patterns = schema.get("patternProperties", {})
    for property in instance:
        if property not in properties and not any(search(each, property) for each in patterns):
            yield property


_OWN = {("jsonschema._utils", "find_additional_properties"): _additional_properties}
"""The functions of ``jsonschema`` the copies call roomkit's instead of."""


def _copied(function: types.FunctionType, names: dict[str, Any]) -> types.FunctionType:
    """A copy of *function* whose module's *names* are those given."""
    copy = types.FunctionType(
        function.__code__,
        {**function.__globals__, **names},
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )
    copy.__kwdefaults__ = function.__kwdefaults__
    return copy
