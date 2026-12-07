"""``unevaluatedProperties`` and ``unevaluatedItems`` as a counted check runs
them (:mod:`~roomkit.tools._mcp_counted_validator`).

Each gathers what the keywords beside it evaluated, and what the subschemas
applied in place did, from those the value satisfies: then it applies its own
subschema to the members or items left. ``jsonschema``'s own gatherings are
not used:

- they apply again each subschema they test, with everything the value
  holds, where these read the verdict the check kept
  (:mod:`~roomkit.tools._mcp_check_verdicts`);
- those of 2019-09 read ``additionalProperties`` and
  ``unevaluatedProperties`` as if they were ``properties``, take what
  ``contains`` matches for evaluated, which only 2020-12 does, and fail on a
  boolean ``items``.

A gathering stops as soon as everything is evaluated. It counts each
subschema it visits, with the work it does there on the value's members or
items and the references it looks up there. It searches with the check's
patterns
(:func:`~roomkit.tools._mcp_check_budget.search`), and follows a reference
where the specification lands it (:mod:`~roomkit.tools._mcp_check_landing`).
``jsonschema`` comes with the ``mcp`` extra: imported where it is used.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from roomkit.tools._mcp_check_budget import (
    LOOKUP,
    MATCHED,
    SCANNED,
    SCOPED,
    WALKED,
    charge,
    search,
)
from roomkit.tools._mcp_check_landing import Keyword, Landing, lands
from roomkit.tools._mcp_check_verdicts import satisfied

_TESTED = ("allOf", "anyOf", "oneOf")
"""What applies subschemas in place, each evaluating only what satisfies it."""

_VISIT_WALKED = (
    "additionalItems",
    "additionalProperties",
    "contains",
    "items",
    "prefixItems",
    "properties",
    "unevaluatedItems",
    "unevaluatedProperties",
)
"""What a gathering walks the value's members or items for, at a subschema
writing it (``contains`` applies its subschema to each item too, counted on
its own)."""

_VISIT_ENTRIES = ("allOf", "anyOf", "oneOf", "dependentSchemas", "properties")
"""What a gathering walks entry by entry, at a subschema writing it."""

_VISIT_LOOKED_UP = ("$ref", "$dynamicRef")
"""The references a gathering looks up by their value, at a subschema
writing them; a ``$recursiveRef`` walks the dynamic scope whatever its
value."""
_VISIT_REFERENCES = (*_VISIT_LOOKED_UP, "$recursiveRef")
"""The references a gathering follows, at a subschema writing them."""


def gathering_keywords(validator: Any) -> dict[str, Keyword]:
    """``unevaluatedProperties`` and ``unevaluatedItems``, where *validator*,
    a ``jsonschema`` validator class, reads them."""
    return {keyword: own for keyword, own in _OWN.items() if keyword in validator.VALIDATORS}


def _unevaluated_properties(
    validator: Any, unevaluated: Any, instance: Any, schema: dict[str, Any]
) -> Iterator[Any]:
    from jsonschema.exceptions import ValidationError

    if not isinstance(instance, dict):
        return
    evaluated = _evaluated_names(validator, instance, schema)
    left = [name for name in instance if name not in evaluated]
    if unevaluated is False:
        if left:
            error = "Unevaluated properties are not allowed (%s %s unexpected)"
            yield ValidationError(error % _extras(sorted(left, key=str)))
        return
    # A name for each error its value gives, as jsonschema writes them.
    invalid = [
        name
        for name in left
        for _ in validator.descend(instance[name], unevaluated, path=name, schema_path=name)
    ]
    if invalid:
        error = (
            "Unevaluated properties are not valid under "
            "the given schema (%s %s unevaluated and invalid)"
        )
        yield ValidationError(error % _extras(invalid))


def _unevaluated_items(
    validator: Any, unevaluated: Any, instance: Any, schema: dict[str, Any]
) -> Iterator[Any]:
    from jsonschema.exceptions import ValidationError

    if not isinstance(instance, list):
        return
    evaluated = _evaluated_indexes(validator, instance, schema)
    invalid = [
        item
        for index, item in enumerate(instance)
        if index not in evaluated and not satisfied(validator, item, unevaluated)
    ]
    if invalid:
        error = "Unevaluated items are not allowed (%s %s unexpected)"
        yield ValidationError(error % _extras(invalid))


_OWN: dict[str, Keyword] = {
    "unevaluatedItems": _unevaluated_items,
    "unevaluatedProperties": _unevaluated_properties,
}


def _extras(extras: list[Any]) -> tuple[str, str]:
    return ", ".join(repr(extra) for extra in extras), "was" if len(extras) == 1 else "were"


def _evaluated_names(validator: Any, instance: dict[str, Any], schema: dict[str, Any]) -> set[str]:
    """The members of *instance* evaluated where *validator* applies
    *schema*, its own ``unevaluatedProperties`` aside."""
    evaluated: set[str] = set()
    for at, each in _in_place(validator, instance, schema):
        if _evaluates_the_rest(at, each, schema, "additionalProperties", "unevaluatedProperties"):
            evaluated.update(instance)
        evaluated.update((_read(at, each, "properties") or {}).keys() & instance.keys())
        patterns = _read(at, each, "patternProperties")
        if patterns:
            evaluated.update(
                name for name in instance if any(search(pattern, name) for pattern in patterns)
            )
        if len(evaluated) == len(instance):
            break
    return evaluated


def _evaluated_indexes(validator: Any, instance: list[Any], schema: dict[str, Any]) -> set[int]:
    """The indexes of *instance* evaluated where *validator* applies
    *schema*, its own ``unevaluatedItems`` aside."""
    evaluated: set[int] = set()
    for at, each in _in_place(validator, instance, schema):
        if _evaluates_the_rest(at, each, schema, "unevaluatedItems"):
            evaluated.update(range(len(instance)))
        if "prefixItems" in at.VALIDATORS:
            evaluated.update(_indexes_of_2020_12(at, instance, each))
        else:
            evaluated.update(_indexes_before_2020_12(instance, each))
        if len(evaluated) == len(instance):
            break
    return evaluated


def _indexes_of_2020_12(
    validator: Any, instance: list[Any], schema: dict[str, Any]
) -> Iterator[int]:
    """``prefixItems`` evaluates the items it has a subschema for, ``items``
    the others, ``contains`` those it matches."""
    if "items" in schema:
        yield from range(len(instance))
    yield from range(min(len(schema.get("prefixItems", ())), len(instance)))
    if "contains" in schema:
        for index, item in enumerate(instance):
            if satisfied(validator, item, schema["contains"]):
                yield index


def _indexes_before_2020_12(instance: list[Any], schema: dict[str, Any]) -> range:
    """``items`` evaluates every item, or, an array, those it has a subschema
    for, and ``additionalItems`` beside it the others."""
    if "items" not in schema:
        return range(0)
    items = schema["items"]
    if isinstance(items, list) and "additionalItems" not in schema:
        return range(min(len(items), len(instance)))
    return range(len(instance))


def _evaluates_the_rest(
    validator: Any, schema: dict[str, Any], gathering: dict[str, Any], *keywords: str
) -> bool:
    """Whether *schema* writes one of *keywords*, which evaluate every member
    or item the others leave: in *gathering*, the schema whose gathering
    asks, only a keyword that is no gathering does."""
    return any(
        _read(validator, schema, keyword) is not None
        and (schema is not gathering or keyword not in _OWN)
        for keyword in keywords
    )


def _read(validator: Any, schema: dict[str, Any], keyword: str) -> Any:
    """What *schema* writes at *keyword*, or ``None`` where it does not, or
    its dialect, *validator*'s, has no such keyword."""
    return schema.get(keyword) if keyword in validator.VALIDATORS else None


def _in_place(
    validator: Any, instance: dict[str, Any] | list[Any], schema: dict[str, Any]
) -> Iterator[tuple[Any, dict[str, Any]]]:
    """What evaluates *instance* where *validator* applies *schema* to it:
    *schema*, and every subschema applied in place from there, each with the
    validator it is read with, and none tested before it is asked for."""
    pending = [iter([(validator, schema)])]
    while pending:
        found = next(pending[-1], None)
        if found is None:
            pending.pop()
            continue
        at, each = found
        if not isinstance(each, dict):
            continue
        charge(_visited(at, each, len(instance)))
        yield at, each
        pending.append(_applied(at, instance, each))


def _applied(
    validator: Any, instance: dict[str, Any] | list[Any], schema: dict[str, Any]
) -> Iterator[tuple[Any, Any]]:
    """The subschemas *schema* applies in place to *instance*, those it tests
    only where *instance* satisfies them."""
    for contents, resolver in _referenced(validator, schema):
        yield validator.evolve(schema=contents, _resolver=resolver), contents
    for each in _written(validator, instance, schema):
        yield validator.evolve(schema=each), each


def _referenced(validator: Any, schema: dict[str, Any]) -> Iterator[Landing]:
    """Where the references *schema* writes land."""
    for keyword in _VISIT_REFERENCES:
        reference = _read(validator, schema, keyword)
        if reference is not None:
            yield lands(validator._resolver, keyword, reference)


def _written(
    validator: Any, instance: dict[str, Any] | list[Any], schema: dict[str, Any]
) -> Iterator[Any]:
    """The subschemas *schema* writes and applies in place to *instance*."""
    if isinstance(instance, dict):
        dependents = _read(validator, schema, "dependentSchemas") or {}
        yield from (each for name, each in dependents.items() if name in instance)
    for keyword in _TESTED:
        for each in _read(validator, schema, keyword) or ():
            if satisfied(validator, instance, each):
                yield each
    condition = _read(validator, schema, "if")
    if condition is None:
        return
    if satisfied(validator, instance, condition):
        yield condition
        yield schema.get("then", True)
    else:
        yield schema.get("else", True)


def _visited(validator: Any, schema: dict[str, Any], width: int) -> int:
    """What a gathering does at *schema*: the keywords it looks up there,
    not every member (applying a subschema counts those, in ``evolve``)."""
    steps = 1
    steps += sum(keyword in schema for keyword in _VISIT_WALKED) * (width // WALKED)
    for keyword in _VISIT_ENTRIES:
        value = schema.get(keyword)
        if isinstance(value, dict | list):
            steps += len(value) // SCANNED
    patterns = schema.get("patternProperties")
    if isinstance(patterns, dict):
        steps += width * len(patterns) // MATCHED
    for keyword in _VISIT_LOOKED_UP:
        reference = schema.get(keyword)
        if isinstance(reference, str):
            steps += looked_up(validator, reference)
    if "$recursiveRef" in schema:
        steps += LOOKUP + SCOPED * scope(validator)
    return steps


def looked_up(validator: Any, reference: str) -> int:
    """What looking *reference* up takes: each step of the JSON pointer it
    follows or, to an anchor's name, each entry of the dynamic scope, which
    ``referencing`` walks for a ``$dynamicAnchor`` whatever the keyword."""
    fragment = reference.partition("#")[2]
    if not fragment or fragment.startswith("/"):
        return LOOKUP * (1 + fragment.count("/"))
    return LOOKUP + SCOPED * scope(validator)


def scope(validator: Any) -> int:
    """The entries of the dynamic scope *validator* resolves in, each looked
    up by a dynamic reference."""
    return sum(1 for _ in validator._resolver.dynamic_scope())
