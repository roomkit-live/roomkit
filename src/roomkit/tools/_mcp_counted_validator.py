"""The ``jsonschema`` validator a result is checked with, every step counted
against its check's budget (:mod:`~roomkit.tools._mcp_check_budget`).

Each dialect's validator class, extended with every keyword counted: one step,
the work it does inside, and the errors it writes, those that search a
pattern searching with the check's (:mod:`~roomkit.tools._mcp_check_patterns`).
Its ``evolve``, which applies a subschema, counts that, and keeps a
subschema that names another dialect on that dialect's counted class.
``jsonschema`` comes with the ``mcp`` extra: imported where it is used.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from typing import Any

from roomkit.tools._mcp_check_budget import (
    APPLIED,
    CHARS,
    LOOKUP,
    MATCHED,
    SCANNED,
    SCOPED,
    WALKED,
    WRITTEN,
    Budget,
    charge,
    charge_shown,
    current,
)
from roomkit.tools._mcp_check_patterns import searching_once
from roomkit.tools._mcp_check_unevaluated import Keyword, own_keywords, scope

_PASSED_UP = frozenset(
    {
        "$ref",
        "$dynamicRef",
        "$recursiveRef",
        "allOf",
        "dependentSchemas",
        "if",
        "patternProperties",
        "prefixItems",
        "properties",
        "propertyNames",
    }
)
"""The keywords that only pass up what the subschemas they apply write,
never an error of their own."""

type _Cost = Callable[[Any, Any, Any, dict[str, Any], Budget], int]


@functools.cache
def counted(validator: Any) -> Any:
    """*validator*'s dialect, every step counted: a ``jsonschema`` validator
    class, extended. The same class for one already counted."""
    from jsonschema import validators

    if getattr(validator, "_ROOMKIT_COUNTED", False):
        return validator
    keywords = {
        keyword: _counted_keyword(keyword, searching_once(function))
        for keyword, function in validator.VALIDATORS.items()
    }
    keywords.update(
        (keyword, _counted_keyword(keyword, function))
        for keyword, function in own_keywords(validator).items()
    )
    extended: Any = validators.extend(validator, keywords)
    extended._ROOMKIT_COUNTED = True
    extended.evolve = _counted_evolve(extended.evolve)
    extended.descend = _counted_descend(extended.descend)
    extended.iter_errors = _counted_iter_errors(extended.iter_errors)
    return extended


def _counted_evolve(evolve: Callable[..., Any]) -> Callable[..., Any]:
    """``evolve`` applies a subschema, building a validator for it: the
    costliest step, counted :data:`APPLIED`, with each member of the
    subschema, which ``jsonschema`` walks there, then again to apply it.
    ``jsonschema`` switches to the dialect a subschema's ``$schema`` names,
    on that dialect's own class; the check goes on with its counted one."""

    def counted_evolve(self: Any, **changes: Any) -> Any:
        schema = changes.get("schema", self.schema)
        charge(APPLIED + (len(schema) // SCANNED if isinstance(schema, dict) else 0))
        evolved = evolve(self, **changes)
        if type(evolved) is type(self) or getattr(evolved, "_ROOMKIT_COUNTED", False):
            return evolved
        return _recounted(evolved)

    return counted_evolve


def _recounted(evolved: Any) -> Any:
    """*evolved*, a validator of a dialect not counted, as its counted class."""
    import attrs

    fields = attrs.fields(type(evolved))
    return counted(type(evolved))(
        **{field.alias: getattr(evolved, field.name) for field in fields if field.init}
    )


def _counted_descend(descend: Callable[..., Any]) -> Callable[..., Any]:
    """A ``false`` subschema writes an error showing its value."""

    def counted_descend(self: Any, instance: Any, schema: Any, *args: Any, **kwargs: Any) -> Any:
        if schema is False:
            charge_shown(instance)
        return descend(self, instance, schema, *args, **kwargs)

    return counted_descend


def _counted_iter_errors(iter_errors: Callable[..., Any]) -> Callable[..., Any]:
    """A ``false`` subschema writes an error showing its value."""

    def counted_iter_errors(self: Any, instance: Any, *args: Any, **kwargs: Any) -> Any:
        if self.schema is False:
            charge_shown(instance)
        return iter_errors(self, instance, *args, **kwargs)

    return counted_iter_errors


def _counted_keyword(keyword: str, function: Keyword) -> Keyword:
    """*function*, the keyword, counting one step, the work it does inside,
    and the errors it writes."""
    cost = _COSTS.get(keyword)
    writes = keyword not in _PASSED_UP

    def counted_keyword(validator: Any, value: Any, instance: Any, schema: dict[str, Any]) -> Any:
        budget = current()
        if budget is None:
            return function(validator, value, instance, schema)
        budget.charge(1 if cost is None else 1 + cost(validator, value, instance, schema, budget))
        errors = function(validator, value, instance, schema)
        if errors is None or not writes:
            return errors
        return _written(errors, budget)

    return counted_keyword


def _written(errors: Iterator[Any], budget: Budget) -> Iterator[Any]:
    """*errors*, each the keyword writes itself counting its writing and its
    message, by its length. Those it passes up from a subschema come set,
    with the keyword they failed; a ``false`` subschema's are counted where
    it is applied."""
    for error in errors:
        if not isinstance(error.validator, str) and error.validator is not None:
            budget.charge(WRITTEN + len(error.message) // CHARS)
        yield error


def _entries(
    validator: Any, value: Any, instance: Any, schema: dict[str, Any], budget: Budget
) -> int:
    """Each entry of the keyword's own array or object it walks."""
    return len(value) // SCANNED if isinstance(value, dict | list) else 0


def _members(
    validator: Any, value: Any, instance: Any, schema: dict[str, Any], budget: Budget
) -> int:
    return len(instance) // WALKED if isinstance(instance, dict) else 0


def _items(
    validator: Any, value: Any, instance: Any, schema: dict[str, Any], budget: Budget
) -> int:
    return len(instance) // WALKED if isinstance(instance, list) else 0


def _entries_or_items(
    validator: Any, value: Any, instance: Any, schema: dict[str, Any], budget: Budget
) -> int:
    if isinstance(value, list):
        return _entries(validator, value, instance, schema, budget)
    return _items(validator, value, instance, schema, budget)


def _other_members(
    validator: Any, value: Any, instance: Any, schema: dict[str, Any], budget: Budget
) -> int:
    """Each member, matched against the patterns too where there are."""
    members = _members(validator, value, instance, schema, budget)
    if "patternProperties" in schema and isinstance(instance, dict):
        members += len(instance) // MATCHED
    return members


def _matched(
    validator: Any, value: Any, instance: Any, schema: dict[str, Any], budget: Budget
) -> int:
    """Each pattern, against each member."""
    if not isinstance(value, dict) or not isinstance(instance, dict):
        return 0
    return len(value) * len(instance) // MATCHED


def _looked_up(
    validator: Any, value: Any, instance: Any, schema: dict[str, Any], budget: Budget
) -> int:
    """A reference's lookup, and each step of the JSON pointer it follows."""
    pointer = value.partition("#")[2] if isinstance(value, str) else ""
    return LOOKUP * (1 + pointer.count("/"))


def _dynamically_looked_up(
    validator: Any, value: Any, instance: Any, schema: dict[str, Any], budget: Budget
) -> int:
    """``$dynamicRef``: to an anchor's name, its lookup walks the dynamic
    scope, a lookup at each entry."""
    looked_up = _looked_up(validator, value, instance, schema, budget)
    fragment = value.partition("#")[2] if isinstance(value, str) else ""
    if not fragment or fragment.startswith("/"):
        return looked_up
    return looked_up + SCOPED * scope(validator)


def _recursively_looked_up(
    validator: Any, value: Any, instance: Any, schema: dict[str, Any], budget: Budget
) -> int:
    """``$recursiveRef``: its lookup walks the dynamic scope, a lookup at
    each entry."""
    return LOOKUP + SCOPED * scope(validator)


def _dependencies(
    validator: Any, value: Any, instance: Any, schema: dict[str, Any], budget: Budget
) -> int:
    if not isinstance(value, dict):
        return 0
    walked = sum(1 + (len(each) if isinstance(each, list) else 0) for each in value.values())
    return walked // SCANNED


def _compared(
    validator: Any, value: Any, instance: Any, schema: dict[str, Any], budget: Budget
) -> int:
    """``const``: a comparison stops within the smaller of the two."""
    return min(budget.size(value), budget.size(instance))


def _each_compared(
    validator: Any, value: Any, instance: Any, schema: dict[str, Any], budget: Budget
) -> int:
    """``enum``: a comparison with each entry."""
    if not isinstance(value, list):
        return 0
    size = budget.size(instance)
    return sum(min(budget.size(each), size) for each in value)


def _pairs_compared(
    validator: Any, value: Any, instance: Any, schema: dict[str, Any], budget: Budget
) -> int:
    """``uniqueItems``: ``jsonschema`` sorts strings or numbers, then compares
    neighbours; anything else it compares pair by pair, each comparison
    stopping within the smaller of the two."""
    if not value or not isinstance(instance, list):
        return 0
    kinds = {type(each) for each in instance}
    if kinds <= {str} or kinds <= {int, float}:
        return len(instance)
    sizes = sorted(budget.size(each) for each in instance)
    # Each item, against every larger one.
    return sum(size * (len(sizes) - 1 - at) for at, size in enumerate(sizes))


_COSTS: dict[str, _Cost] = {
    "$dynamicRef": _dynamically_looked_up,
    "$recursiveRef": _recursively_looked_up,
    "$ref": _looked_up,
    "additionalItems": _items,
    "additionalProperties": _other_members,
    "allOf": _entries,
    "anyOf": _entries,
    "const": _compared,
    "contains": _items,
    "dependencies": _dependencies,
    "dependentRequired": _dependencies,
    "dependentSchemas": _entries,
    "enum": _each_compared,
    "items": _entries_or_items,
    "oneOf": _entries,
    "patternProperties": _matched,
    "prefixItems": _entries,
    "properties": _entries,
    "propertyNames": _members,
    "required": _entries,
    "type": _entries,
    "unevaluatedItems": _items,
    "unevaluatedProperties": _members,
    "uniqueItems": _pairs_compared,
}
"""The work a keyword does inside, beyond its own step."""
