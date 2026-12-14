"""The ``jsonschema`` validator a result is checked with, every step counted
against its check's budget (:mod:`~roomkit.tools._mcp_check_budget`).

Each dialect's validator class, extended with every keyword counted, one step
and the work it does inside, those that search a pattern searching with the
check's (:mod:`~roomkit.tools._mcp_check_patterns`), and roomkit's own
``anyOf``, ``oneOf`` and ``multipleOf`` in place of ``jsonschema``'s
(:func:`_roomkit_s`). The references
(:mod:`~roomkit.tools._mcp_check_landing`), ``unevaluatedProperties`` and
``unevaluatedItems`` (:mod:`~roomkit.tools._mcp_check_unevaluated`) are
roomkit's own.

Its ``evolve``, which applies a subschema, counts that, and keeps a subschema
that names another dialect on that dialect's counted class. Its
``iter_errors`` and ``descend``, which apply a schema's keywords to a value,
are one loop, roomkit's own (:func:`_errors`): it counts the errors written,
keeps the verdicts the gatherings read
(:mod:`~roomkit.tools._mcp_check_verdicts`) and runs these last, with no
frame beside ``jsonschema``'s, which bounds how deep a result may nest.
``jsonschema`` comes with the ``mcp`` extra: imported where it is used.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from roomkit.tools._mcp_check_budget import (
    APPLIED,
    LOOKUP,
    MATCHED,
    MESSAGE,
    SCANNED,
    SCOPED,
    WALKED,
    WRITTEN,
    Budget,
    charge,
    charge_refused,
    current,
)
from roomkit.tools._mcp_check_context import any_of, one_of
from roomkit.tools._mcp_check_items import additional_items
from roomkit.tools._mcp_check_landing import Keyword, applied_resolver, reference_keywords
from roomkit.tools._mcp_check_numbers import multiple_of
from roomkit.tools._mcp_check_patterns import searching_once
from roomkit.tools._mcp_check_unevaluated import gathering_keywords, looked_up, scope
from roomkit.tools._mcp_check_verdicts import GATHERINGS, kept, verdict_key

_NOT_IN_A_PATH = frozenset({"if", "$ref"})
"""The keywords ``jsonschema`` leaves out of an error's path in the schema."""

type _Cost = Callable[[Any, Any, Any, dict[str, Any], Budget], int]


@functools.cache
def counted(validator: Any) -> Any:
    """*validator*'s dialect, every step counted: a ``jsonschema`` validator
    class, extended. The same class for one already counted."""
    from jsonschema import validators

    if getattr(validator, "_ROOMKIT_COUNTED", False):
        return validator
    keywords = {
        keyword: searching_once(_roomkit_s(function))
        for keyword, function in validator.VALIDATORS.items()
    }
    keywords |= reference_keywords(validator) | gathering_keywords(validator)
    extended: Any = validators.extend(
        validator,
        {keyword: _counted_keyword(keyword, function) for keyword, function in keywords.items()},
    )
    extended._ROOMKIT_COUNTED = True
    extended.evolve = _counted_evolve(extended.evolve)
    extended.descend = _counted_descend(extended.descend)
    extended.iter_errors = _counted_iter_errors(extended.iter_errors)
    return extended


def _roomkit_s(function: Any) -> Any:
    """*function*, a keyword of ``jsonschema``, or roomkit's copy of it where
    the check runs one: ``anyOf`` and ``oneOf`` keeping of their context what
    the error shown reads (:mod:`~roomkit.tools._mcp_check_context`),
    ``multipleOf`` dividing decimals (:mod:`~roomkit.tools._mcp_check_numbers`),
    ``additionalItems`` beside an array of ``items`` only
    (:mod:`~roomkit.tools._mcp_check_items`)."""
    from jsonschema import _keywords, _legacy_keywords

    own = {
        _keywords.anyOf: any_of,
        _keywords.oneOf: one_of,
        _keywords.multipleOf: multiple_of,
        _legacy_keywords.additionalItems: additional_items,
    }
    return own.get(function, function)


def _counted_evolve(evolve: Callable[..., Any]) -> Callable[..., Any]:
    """``evolve`` applies a subschema, building a validator for it: the
    costliest step, counted :data:`APPLIED`, with each member of the
    subschema, which ``jsonschema`` walks there, then again to apply it.
    ``jsonschema`` switches to the dialect a subschema's ``$schema`` names,
    on that dialect's own class; the check goes on with its counted one. A
    subschema that starts a resource resolves its references there, which
    ``contains``, ``if``, ``not`` and ``oneOf`` leave out."""

    def counted_evolve(self: Any, **changes: Any) -> Any:
        schema = changes.get("schema", self.schema)
        charge(APPLIED + (len(schema) // SCANNED if isinstance(schema, dict) else 0))
        if "schema" in changes and "_resolver" not in changes:
            changes["_resolver"] = applied_resolver(self, schema)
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
    """``jsonschema``'s *descend* keeps what is no object: a boolean, a
    ``false`` writing an error that shows its value, or no schema, on which
    it fails."""

    def counted_descend(
        self: Any,
        instance: Any,
        schema: Any,
        path: Any = None,
        schema_path: Any = None,
        resolver: Any = None,
    ) -> Any:
        if isinstance(schema, dict):
            changes = {} if resolver is None else {"_resolver": resolver}
            return _errors(self.evolve(schema=schema, **changes), instance, path, schema_path)
        if schema is False:
            charge_refused(instance)
        return descend(self, instance, schema, path, schema_path, resolver)

    return counted_descend


def _counted_iter_errors(iter_errors: Callable[..., Any]) -> Callable[..., Any]:
    """As ``descend``: what tells whether a value satisfies a subschema, as
    ``if`` and ``oneOf`` ask, goes through here."""

    def counted_iter_errors(self: Any, instance: Any) -> Any:
        if isinstance(self.schema, dict):
            return _errors(self, instance)
        if self.schema is False:
            charge_refused(instance)
        return iter_errors(self, instance)

    return counted_iter_errors


def _errors(
    validator: Any, instance: Any, path: Any = None, schema_path: Any = None
) -> Iterator[Any]:
    """The errors of *validator*'s schema, an object, applied to *instance*,
    each completed as ``jsonschema`` completes it on its way up, the verdict
    kept once it is known."""
    schema = validator.schema
    verdicts = kept(instance)
    key = None
    if verdicts is not None:
        key = verdict_key(type(validator), instance, schema, validator._resolver)
    valid = True
    for keyword, value, function in _keywords(validator, schema):
        for error in function(validator, value, instance, schema) or ():
            if valid and verdicts is not None:
                verdicts[key] = False
            valid = False
            _charge_written(error)
            error._set(
                validator=keyword,
                validator_value=value,
                instance=instance,
                schema=schema,
                type_checker=validator.TYPE_CHECKER,
            )
            if keyword not in _NOT_IN_A_PATH:
                error.schema_path.appendleft(keyword)
            if path is not None:
                error.path.appendleft(path)
            if schema_path is not None:
                error.schema_path.appendleft(schema_path)
            yield error
    if valid and verdicts is not None:
        verdicts[key] = True


def _keywords(validator: Any, schema: dict[str, Any]) -> list[tuple[str, Any, Keyword]]:
    """The keywords of *schema* its dialect, *validator*'s, reads, in the
    order written, the gatherings after the others: by then the check
    applied to the value every subschema a gathering tests, or nearly."""
    applicable: Iterable[tuple[str, Any]] = type(validator)._APPLICABLE_VALIDATORS(schema)
    functions = validator.VALIDATORS
    keywords = [
        (keyword, value, functions[keyword])
        for keyword, value in applicable
        if keyword in functions
    ]
    if not GATHERINGS.isdisjoint(schema):
        keywords.sort(key=lambda each: each[0] in GATHERINGS)
    return keywords


def _charge_written(error: Any) -> None:
    """*error*, where the keyword that gives it wrote it: its writing and its
    message, by its length. One passed up from a subschema comes completed,
    with the keyword it failed, and takes one step at each level it passes; a
    ``false`` subschema's is counted where it is applied."""
    if isinstance(error.validator, str) or error.validator is None:
        charge(1)
    else:
        charge(WRITTEN + len(error.message) // MESSAGE)


def _counted_keyword(keyword: str, function: Keyword) -> Keyword:
    """*function*, the keyword, counting one step and the work it does inside."""
    cost = _COSTS.get(keyword)

    def counted_keyword(validator: Any, value: Any, instance: Any, schema: dict[str, Any]) -> Any:
        budget = current()
        if budget is not None:
            inside = 0 if cost is None else cost(validator, value, instance, schema, budget)
            budget.charge(1 + inside)
        return function(validator, value, instance, schema)

    return counted_keyword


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
    """``$ref`` and ``$dynamicRef``: a JSON pointer step by step, an anchor's
    name through the dynamic scope."""
    return looked_up(validator, value) if isinstance(value, str) else LOOKUP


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
    "$dynamicRef": _looked_up,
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
