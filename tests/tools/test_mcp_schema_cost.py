"""What checking a result against an output schema counts (RFC §21.2, RMK-2336).

roomkit-rs counts by the same rule: each row pins one rule's count, and each
pair lands on a bound exactly. What the shapes that cost the engine
exponential time get, and the cases kept, are in ``tests/test_mcp_listing.py``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from roomkit.tools._mcp_output_schema import read_schema
from roomkit.tools._mcp_result import check_structured_content
from roomkit.tools._mcp_schema_cost import BASE, PER, SchemaCost

pytest.importorskip("jsonschema")

_D4 = "http://json-schema.org/draft-04/schema#"
_D7 = "http://json-schema.org/draft-07/schema#"
_D2019 = "https://json-schema.org/draft/2019-09/schema"
_META = "https://json-schema.org/draft/2020-12/schema"

# Each schema, a result, and what checking the result counts.
_COUNTS = {
    "a-subschema-counts-one": ({"type": "integer"}, 1, 1),
    "a-boolean-counts-one": ({"allOf": [True, False]}, 1, 3),
    "every-branch-counts": ({"anyOf": [{}, {}, {}], "oneOf": [{}], "not": {}}, 1, 6),
    "if-with-the-costlier-of-then-and-else": (
        {"if": {}, "then": {"allOf": [{}, {}]}, "else": {}},
        1,
        5,
    ),
    "properties-to-the-members-they-name": (
        {"properties": {"a": {}, "b": {}}},
        {"a": 1, "c": 2},
        2,
    ),
    "pattern-properties-to-every-member": (
        {"patternProperties": {"^x": {}}},
        {"a": 1, "b": 2},
        3,
    ),
    "additional-properties-to-the-members-not-named": (
        {"properties": {"a": {}}, "additionalProperties": {}},
        {"a": 1, "b": 2, "c": 3},
        4,
    ),
    "property-names-to-every-name": ({"propertyNames": {}}, {"a": 1, "b": 2}, 3),
    "dependent-schema-where-the-member-is": (
        {"dependentSchemas": {"a": {}, "z": {}}},
        {"a": 1},
        2,
    ),
    "draft-4-dependencies-schemas-only": (
        {"$schema": _D4, "dependencies": {"a": {}, "b": ["a"]}},
        {"a": 1, "b": 2},
        2,
    ),
    "prefix-items-then-items": ({"prefixItems": [{}], "items": {}}, [1, 2, 3], 4),
    "draft-7-items-then-additional-items": (
        {"$schema": _D7, "items": [{}], "additionalItems": {}},
        [1, 2, 3],
        4,
    ),
    "contains-to-every-item": ({"contains": {}}, [1, 2], 3),
    "a-reference-counts-its-target": ({"$defs": {"x": {}}, "$ref": "#/$defs/x"}, 1, 2),
    "draft-7-siblings-of-a-ref-unread": (
        {"$schema": _D7, "definitions": {"i": {}}, "$ref": "#/definitions/i", "allOf": [{}]},
        1,
        2,
    ),
    # #n lands on the root, which declares n, or on t: the costlier, the root.
    "dynamic-ref-the-costliest-landing": (
        {
            "$dynamicAnchor": "n",
            "allOf": [{}, {}, {}],
            "$defs": {"t": {"$dynamicAnchor": "n"}},
            "properties": {"c": {"$dynamicRef": "#n"}},
        },
        {"c": 1},
        9,
    ),
    "recursive-ref-at-each-member": (
        {
            "$schema": _D2019,
            "$recursiveAnchor": True,
            "properties": {"c": {"$recursiveRef": "#"}},
        },
        {"c": {"c": 1}},
        5,
    ),
    "held-meta-schema-64-per-value": (
        {"properties": {"s": {"$ref": _META}}},
        {"s": {"type": "integer"}},
        130,
    ),
    "document-not-held-counts-one": (
        {"properties": {"n": {"$ref": "https://x.invalid/a"}}},
        {"n": 1},
        3,
    ),
    # a, its allOf member, b and b's first anyOf member join one cycle.
    "a-cycle-at-one-place-once-per-entry": (
        {
            "$defs": {
                "a": {"allOf": [{"$ref": "#/$defs/b"}]},
                "b": {"anyOf": [{"$ref": "#/$defs/a"}, {}]},
            },
            "$ref": "#/$defs/a",
        },
        1,
        6,
    ),
    "a-recursion-entered-again-at-each-member": (
        {"$defs": {"t": {"properties": {"c": {"$ref": "#/$defs/t"}}}}, "$ref": "#/$defs/t"},
        {"c": {"c": {}}},
        6,
    ),
    # 1, allOf's member 2, unevaluatedProperties on both members 2, then the
    # gathering: the member again 2, its gathering 0, both members again 2.
    "unevaluated-properties-gathers-in-place-again": (
        {"allOf": [{"properties": {"a": {}}}], "unevaluatedProperties": {}},
        {"a": 1, "b": 2},
        9,
    ),
    "the-gathering-follows-a-reference-without-counting-it": (
        {
            "$defs": {"b": {"properties": {"a": {}}}},
            "$ref": "#/$defs/b",
            "unevaluatedProperties": False,
        },
        {"a": 1},
        5,
    ),
    "the-gathering-applies-additional-properties-to-every-member": (
        {"properties": {"a": {}}, "additionalProperties": {}, "unevaluatedProperties": False},
        {"a": 1, "b": 2},
        9,
    ),
    "unevaluated-items-gathers-every-item": (
        {"prefixItems": [{}], "unevaluatedItems": {}},
        [1, 2],
        6,
    ),
    "a-gatherer-on-a-value-of-the-other-kind-gathers-nothing": (
        {"allOf": [{}], "unevaluatedItems": False},
        {"a": 1},
        2,
    ),
}


@pytest.mark.parametrize(("schema", "result", "count"), _COUNTS.values(), ids=_COUNTS)
def test_a_check_counts_by_the_rule(schema: dict[str, Any], result: Any, count: int) -> None:
    assert _cost(schema).count(result) == count


# Each schema, and what reading it counts: its subschemas writing an
# unevaluated keyword, each applied to a value that holds nothing.
_READ_COUNTS = {
    "no-gatherer": ({"allOf": [{}, {}]}, 0),
    "a-gatherer-under-an-absent-property": (
        {"properties": {"p": {"allOf": [{}, {}], "unevaluatedProperties": False}}},
        5,
    ),
    "both-gatherings-on-an-empty-value": (
        {"allOf": [{}], "unevaluatedProperties": False, "unevaluatedItems": False},
        4,
    ),
    "a-gatherer-reaching-a-cycle-never-ends": (
        {
            "$defs": {"a": {"allOf": [{"$ref": "#/$defs/a"}]}},
            "properties": {"p": {"$ref": "#/$defs/a", "unevaluatedProperties": False}},
        },
        None,
    ),
}


@pytest.mark.parametrize(("schema", "count"), _READ_COUNTS.values(), ids=_READ_COUNTS)
def test_a_reading_counts_its_gatherers(schema: dict[str, Any], count: int | None) -> None:
    assert _cost(schema).gathered() == count


def check_pair(extra: int) -> dict[str, Any]:
    """A root applying ``many`` 49 times, which applies ``one``, 48
    branches, 42 times: 1 + 49 x (2 + 42 x (2 + 48)) + *extra*, each
    reference counting 1."""
    return {
        "$defs": {
            "many": {"allOf": [{"$ref": "#/$defs/one"} for _ in range(42)]},
            "one": {"anyOf": [True] * 48},
        },
        "allOf": [{"$ref": "#/$defs/many"} for _ in range(49)] + [True] * extra,
    }


def read_pair(referenced: bool) -> dict[str, Any]:
    """A gatherer under a property no result holds, read in 87 subschemas.

    On a value that holds nothing it counts 1; 37 x 876 as its ``allOf``
    applies ``many`` (the reference 1, ``many`` 1, its 46 references to
    ``one`` 19 each); 37 x (876 + 46 x 36) as the gathering applies each
    member again and gathers it (``many``'s references applied again, 19,
    and gathered, ``one``'s 17 branches); 2 for its ``true``, applied, then
    applied again; and 1 for its ``$ref`` to ``true``, applied, then followed
    but not applied by the gathering. Without the ``$ref``, a second ``true``
    counts one more.
    """
    gatherer: dict[str, Any] = {
        "allOf": [{"$ref": "#/$defs/many"} for _ in range(37)] + [True] * (1 if referenced else 2),
        "unevaluatedProperties": False,
    }
    if referenced:
        gatherer["$ref"] = "#/$defs/true"
    return {
        "$defs": {
            "true": True,
            "many": {"allOf": [{"$ref": "#/$defs/one"} for _ in range(46)]},
            "one": {"anyOf": [True] * 17},
        },
        "properties": {"p": gatherer},
    }


_CHECKED = {"n": [1, 2, 3, 4, 5, 6, 7, 8]}  # ten values
_CHECK_BOUND = BASE + PER * 10
_READ_BOUND = BASE + PER * 87

# Each schema, the result checked, whether the bound is the reading's (else
# the check's), what that counts, and the call's error: none at the bound,
# past it the schema invalid.
_PAIRS = {
    "check-at-its-bound": (check_pair(extra=1), _CHECKED, False, _CHECK_BOUND, None),
    "check-past-its-bound": (
        check_pair(extra=2),
        _CHECKED,
        False,
        _CHECK_BOUND + 1,
        "Invalid schema for tool count: checking this result is too costly"
        " (more than 103000 subschema applications)",
    ),
    "read-at-its-bound": (read_pair(referenced=True), {}, True, _READ_BOUND, None),
    "read-past-its-bound": (
        read_pair(referenced=False),
        {},
        True,
        _READ_BOUND + 1,
        "Invalid schema for tool count: it is too costly to check"
        " (more than 126100 subschema applications)",
    ),
}


@pytest.mark.parametrize(
    ("schema", "result", "read", "count", "error"), _PAIRS.values(), ids=_PAIRS
)
def test_a_count_at_its_bound_passes_and_one_past_it_fails_the_call(
    schema: dict[str, Any], result: Any, read: bool, count: int, error: str | None
) -> None:
    cost = _cost(schema)
    assert (cost.gathered() if read else cost.count(result)) == count
    checked = SimpleNamespace(structured_content=result)
    if error is None:
        check_structured_content("count", schema, checked)
        return
    with pytest.raises(RuntimeError) as raised:
        check_structured_content("count", schema, checked)
    assert str(raised.value) == error


def _cost(schema: dict[str, Any]) -> SchemaCost:
    cost = read_schema("count", schema).cost
    assert cost is not None
    return cost
