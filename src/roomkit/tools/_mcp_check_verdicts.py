"""What a counted check keeps of the subschemas it applied
(:mod:`~roomkit.tools._mcp_counted_validator`).

``unevaluatedProperties`` and ``unevaluatedItems`` gather what the subschemas
applied in place evaluated, from those the value satisfies. ``jsonschema``
applies each again to know, with everything the value holds, which the check
has just applied: a closed object holding closed objects, as any recursive
closed model has, doubles that work at each level of the result. So the
check of a schema that gathers (:func:`gathers`) keeps whether each object
and array satisfied each subschema applied to it (:func:`kept`), and a
gathering reads it (:func:`satisfied`).

Only a gathering reads a verdict kept: everything else is applied, and
counted, each time the schema applies it. A check keeps its most recent
verdicts only, in a bounded memory
(:class:`~roomkit.tools._mcp_check_budget.Verdicts`).
"""

from __future__ import annotations

from typing import Any

from roomkit.tools._mcp_check_budget import SCANNED, Verdicts, charge, current
from roomkit.tools._mcp_check_landing import applied_resolver

GATHERINGS = frozenset({"unevaluatedItems", "unevaluatedProperties"})
"""The keywords that gather what the subschemas applied in place evaluated."""


def gathers(schema: Any) -> bool:
    """Whether *schema* writes a gathering anywhere, a place only a reference
    reaches included."""
    pending = [schema]
    while pending:
        each = pending.pop()
        if isinstance(each, list):
            pending.extend(each)
        elif isinstance(each, dict):
            if not GATHERINGS.isdisjoint(each):
                return True
            pending.extend(each.values())
    return False


def kept(instance: Any) -> Verdicts | None:
    """The verdicts the check running keeps, by :func:`verdict_key`, where it
    keeps one on *instance*: applying a subschema to a value that holds none
    goes no further."""
    budget = current()
    return None if budget is None or not isinstance(instance, dict | list) else budget.verdicts


def verdict_key(dialect: Any, instance: Any, schema: Any, resolver: Any) -> tuple[Any, ...]:
    """What the verdict of applying *schema* to *instance* depends on: both,
    alive as long as the check, the *dialect* it is read in, a validator
    class, and where its references resolve and land, *resolver*. A dynamic
    reference lands in the outermost resource of the dynamic scope declaring
    its anchor, so each counts once, where it is outermost; the one the
    schema is in joins the scope as soon as a reference leaves it."""
    base = resolver._base_uri
    scope = [base, *(uri for uri, _ in resolver.dynamic_scope())]
    charge(1 + len(scope) // SCANNED)
    return dialect, id(instance), id(schema), base, tuple(dict.fromkeys(reversed(scope)))


def satisfied(validator: Any, instance: Any, schema: Any) -> bool:
    """Whether *instance* satisfies *schema*, a subschema *validator* applies,
    as a gathering asks it: read where the check applied it, applied here
    otherwise."""
    if isinstance(schema, bool):
        return schema
    verdicts = kept(instance)
    if verdicts is not None and isinstance(schema, dict):
        # A subschema naming its own dialect is applied in it.
        dialect = type(validator.evolve(schema=schema) if "$schema" in schema else validator)
        resolver = applied_resolver(validator, schema)
        verdict = verdicts.get(verdict_key(dialect, instance, schema, resolver))
        if verdict is not None:
            return verdict
    return validator.evolve(schema=schema).is_valid(instance)
