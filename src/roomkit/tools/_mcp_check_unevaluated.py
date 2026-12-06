"""``unevaluatedProperties`` and ``unevaluatedItems`` as a counted check runs
them (:mod:`~roomkit.tools._mcp_counted_validator`).

jsonschema 4.26's own keywords, gathering what was evaluated with the
function the dialect's keyword calls, but testing it in a set, where
``jsonschema`` tests a list, which made each quadratic in the value's
members or items. The gathering walks with a validator that counts each
subschema it visits, with the work it does there on each member or item
and the references it looks up there; it searches with the check's
patterns (:mod:`~roomkit.tools._mcp_check_patterns`), and a 2019-09
gathering follows a ``$recursiveRef`` where the specification lands it
(:mod:`~roomkit.tools._mcp_check_landing`).
``jsonschema`` comes with the ``mcp`` extra: imported where it is used.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

from roomkit.tools._mcp_check_budget import LOOKUP, MATCHED, SCANNED, SCOPED, WALKED, charge
from roomkit.tools._mcp_check_landing import landing_as_specified
from roomkit.tools._mcp_check_patterns import searching_once

type Keyword = Callable[[Any, Any, Any, dict[str, Any]], Any]

_GATHERS = {
    "unevaluatedItems": "find_evaluated_item_indexes_by_schema",
    "unevaluatedProperties": "find_evaluated_property_keys_by_schema",
}
"""The gathering of what was evaluated each keyword calls, by its name where
the dialect's own keyword finds it."""

_VISIT_WALKED = frozenset(
    {"additionalItems", "contains", "items", "properties", "unevaluatedItems"}
)
"""What a gathering walks once per member or item of the value, at a
subschema writing it (``contains`` and ``unevaluatedItems`` apply their
subschema to each item too, counted on its own)."""

_VISIT_APPLIED = frozenset({"additionalProperties", "unevaluatedProperties"})
"""What a gathering applies to each member of the value, a boolean included,
at a subschema writing it."""

_VISIT_ENTRIES = frozenset(
    {"allOf", "anyOf", "oneOf", "dependentSchemas", "prefixItems", "properties"}
)
"""What a gathering walks entry by entry, at a subschema writing it."""

_VISIT_LOOKED_UP = ("$ref", "$dynamicRef")
"""The references a gathering looks up by their value, at a subschema
writing them; a ``$recursiveRef``, which the 2019-09 gatherings follow, walks
the dynamic scope whatever its value."""


def own_keywords(validator: type) -> dict[str, Keyword]:
    """``unevaluatedProperties`` and ``unevaluatedItems``, with the gathering
    *validator*'s own keyword calls; none where it calls another, which
    stays as it is."""
    owned: dict[str, Keyword] = {}
    for keyword, name in _GATHERS.items():
        function = getattr(validator, "VALIDATORS", {}).get(keyword)
        gather = getattr(function, "__globals__", {}).get(name)
        if gather is not None:
            owned[keyword] = _OWN[keyword](searching_once(landing_as_specified(gather)))
    return owned


class _Gathering:
    """The validator ``jsonschema``'s gathering of what was evaluated walks
    with: it tests each subschema it visits for a boolean first, and each
    is counted there, with the work done at it on each member or item of
    the value. Everything else is the validator's."""

    __slots__ = ("_validator", "_width")

    def __init__(self, validator: Any, width: int) -> None:
        self._validator = validator
        self._width = width

    def is_type(self, instance: Any, type: str) -> bool:
        if type == "boolean" and isinstance(instance, dict):
            charge(_visited(self._validator, instance, self._width))
        return self._validator.is_type(instance, type)

    def evolve(self, **changes: Any) -> _Gathering:
        return _Gathering(self._validator.evolve(**changes), self._width)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._validator, name)


def _visited(validator: Any, schema: dict[str, Any], width: int) -> int:
    """What a gathering does at *schema*: the keywords it looks up there,
    not every member (applying a subschema counts those, in ``evolve``)."""
    steps = 1
    steps += sum(keyword in schema for keyword in _VISIT_WALKED) * (width // WALKED)
    steps += sum(keyword in schema for keyword in _VISIT_APPLIED) * width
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


def _extras(extras: list[Any]) -> tuple[str, str]:
    return ", ".join(repr(extra) for extra in extras), "was" if len(extras) == 1 else "were"


def _own_unevaluated_items(gather: Callable[..., list[int]]) -> Keyword:
    from jsonschema.exceptions import ValidationError

    def unevaluated_items(
        validator: Any, unevaluated: Any, instance: Any, schema: dict[str, Any]
    ) -> Iterator[Any]:
        if not validator.is_type(instance, "array"):
            return
        evaluated = set(gather(_Gathering(validator, len(instance)), instance, schema))
        unevaluated_items = [item for index, item in enumerate(instance) if index not in evaluated]
        if unevaluated_items:
            error = "Unevaluated items are not allowed (%s %s unexpected)"
            yield ValidationError(error % _extras(unevaluated_items))

    return unevaluated_items


def _own_unevaluated_properties(gather: Callable[..., list[str]]) -> Keyword:
    from jsonschema.exceptions import ValidationError

    def unevaluated_properties(
        validator: Any, unevaluated: Any, instance: Any, schema: dict[str, Any]
    ) -> Iterator[Any]:
        if not validator.is_type(instance, "object"):
            return
        evaluated = set(gather(_Gathering(validator, len(instance)), instance, schema))
        unevaluated_keys = []
        for property in instance:
            if property not in evaluated:
                for _ in validator.descend(
                    instance[property], unevaluated, path=property, schema_path=property
                ):
                    unevaluated_keys.append(property)  # noqa: PERF401 -- as jsonschema's
        if not unevaluated_keys:
            return
        if unevaluated is False:
            error = "Unevaluated properties are not allowed (%s %s unexpected)"
            yield ValidationError(error % _extras(sorted(unevaluated_keys, key=str)))
        else:
            error = (
                "Unevaluated properties are not valid under "
                "the given schema (%s %s unevaluated and invalid)"
            )
            yield ValidationError(error % _extras(unevaluated_keys))

    return unevaluated_properties


_OWN: dict[str, Callable[[Callable[..., Any]], Keyword]] = {
    "unevaluatedItems": _own_unevaluated_items,
    "unevaluatedProperties": _own_unevaluated_properties,
}
