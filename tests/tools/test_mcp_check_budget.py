"""What checking a result may spend (RFC §21.2, RMK-2336).

Python's engine counts its own work and stops at once past its budget,
50 000 steps plus 25 per value of the result: a shape that makes the check
exponential, or amplifies what one keyword does, fails the call quickly,
and an ordinary large result passes. roomkit-rs counts with its own engine;
the two agree far from the budget (``tests/test_mcp_listing.py``).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from roomkit.tools._mcp_output_schema import read_schema
from roomkit.tools._mcp_result import check_structured_content

jsonschema = pytest.importorskip("jsonschema")

_D4 = "http://json-schema.org/draft-04/schema#"
_D7 = "http://json-schema.org/draft-07/schema#"
_D2019 = "https://json-schema.org/draft/2019-09/schema"
_D2020 = "https://json-schema.org/draft/2020-12/schema"
_TOO_COSTLY = "Invalid schema for tool count: checking this result is too costly"


def _diamonds(levels: int, key: str = "$defs") -> dict[str, Any]:
    """Definitions l0 to *levels*, each applying the next twice."""
    defs: dict[str, Any] = {
        f"l{i}": {"allOf": [{"$ref": f"#/{key}/l{i + 1}"}, {"$ref": f"#/{key}/l{i + 1}"}]}
        for i in range(levels)
    }
    defs[f"l{levels}"] = {"type": "object"}
    return defs


def _landing_back(dialect: str, anchor: dict[str, Any]) -> dict[str, Any]:
    """A root applying 2 ** 9 subschemas, which its dialect's meta-schema,
    applied to a member, lands back on at each subschema the member holds."""
    return {
        "$schema": dialect,
        "$id": "https://schemas.invalid/tool",
        **anchor,
        "$defs": _diamonds(8),
        "allOf": [{"$ref": "#/$defs/l0"}],
        "properties": {"s": {"$ref": dialect}},
    }


# Each schema, and a result whose check runs past its budget.
_PAST_ITS_BUDGET = {
    "an-in-place-cycle": (
        {
            "$defs": {
                "a": {"allOf": [{"$ref": "#/$defs/b"}, {"$ref": "#/$defs/a"}]},
                "b": {"items": {"type": "integer", "minimum": 0}},
            },
            "$ref": "#/$defs/a",
        },
        list(range(300)),
    ),
    "a-nested-draft-07-dependencies": (
        {
            "$defs": _diamonds(14),
            "properties": {"p": {"$schema": _D7, "dependencies": {"a": {"$ref": "#/$defs/l0"}}}},
        },
        {"p": {"a": 1}},
    ),
    "a-nested-2020-12-gatherer": (
        {
            "$schema": _D7,
            "definitions": _diamonds(14, "definitions"),
            "properties": {
                "p": {"$schema": _D2020, "unevaluatedProperties": {"$ref": "#/definitions/l0"}}
            },
        },
        {"p": {"a": {}}},
    ),
    "a-nested-2020-12-prefix-items": (
        {
            "$schema": _D4,
            "definitions": _diamonds(14, "definitions"),
            "properties": {
                "p": {"$schema": _D2020, "prefixItems": [{"$ref": "#/definitions/l0"}]}
            },
        },
        {"p": [{}]},
    ),
    "a-meta-schema-landing-back-by-dynamic-anchor": (
        _landing_back(_D2020, {"$dynamicAnchor": "meta"}),
        {"s": {"allOf": [{} for _ in range(100)]}},
    ),
    "a-meta-schema-landing-back-by-recursive-anchor": (
        _landing_back(_D2019, {"$recursiveAnchor": True}),
        {"s": {"allOf": [{} for _ in range(100)]}},
    ),
    "unique-items-compared-pair-by-pair": (
        {"uniqueItems": True},
        [{"a": i} for i in range(1000)],
    ),
    "enum-compared-entry-by-entry": (
        {"items": {"enum": [{"a": -i} for i in range(1, 2001)] + [{"a": 0}]}},
        [{"a": 0} for _ in range(30)],
    ),
    "a-gathering-walking-every-member-at-each-subschema": (
        {
            "allOf": [{"additionalProperties": True} for _ in range(100)],
            "unevaluatedProperties": False,
        },
        {f"k{i}": 0 for i in range(1000)},
    ),
    "errors-each-showing-the-whole-value": (
        {"$schema": _D7, "anyOf": [{"type": "string"} for _ in range(700)]},
        {f"k{i}": i for i in range(1000)},
    ),
}


@pytest.mark.parametrize(("schema", "result"), _PAST_ITS_BUDGET.values(), ids=_PAST_ITS_BUDGET)
def test_a_check_past_its_budget_fails_the_call(schema: dict[str, Any], result: Any) -> None:
    with pytest.raises(RuntimeError) as raised:
        check_structured_content("count", schema, SimpleNamespace(structured_content=result))
    assert str(raised.value).startswith(_TOO_COSTLY)


def test_the_budget_is_50_000_steps_plus_25_per_value() -> None:
    schema = {"$defs": _diamonds(14), "$ref": "#/$defs/l0"}
    with pytest.raises(RuntimeError) as raised:
        check_structured_content("count", schema, SimpleNamespace(structured_content={"a": [1]}))
    assert str(raised.value) == f"{_TOO_COSTLY} (more than 50075 validation steps)"


def _union(variants: int, fields: int) -> dict[str, Any]:
    """A Pydantic-style union: an array of models told apart by a ``kind``."""
    field = {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": None}
    defs = {
        f"M{v}": {
            "type": "object",
            "title": f"M{v}",
            "properties": {
                **{f"f{j}": dict(field) for j in range(fields)},
                "kind": {"const": f"k{v}", "type": "string"},
            },
            "required": ["kind"],
        }
        for v in range(variants)
    }
    return {
        "$defs": defs,
        "type": "array",
        "items": {"anyOf": [{"$ref": f"#/$defs/M{v}"} for v in range(variants)]},
    }


# Each schema, and an ordinary large result that passes.
_WITHIN_ITS_BUDGET = {
    "a-pydantic-style-union": (
        _union(4, 6),
        [{**{f"f{j}": j for j in range(6)}, "kind": f"k{i % 4}"} for i in range(200)],
    ),
    "a-strict-array-gathered-once": (
        {"prefixItems": [{}], "contains": True, "unevaluatedItems": False},
        [0] * 5000,
    ),
    "a-strict-object-gathered-once": (
        {"additionalProperties": {"type": "integer"}, "unevaluatedProperties": False},
        {f"k{i}": i for i in range(3000)},
    ),
}


@pytest.mark.parametrize(("schema", "result"), _WITHIN_ITS_BUDGET.values(), ids=_WITHIN_ITS_BUDGET)
def test_an_ordinary_large_result_passes(schema: dict[str, Any], result: Any) -> None:
    check_structured_content("count", schema, SimpleNamespace(structured_content=result))


# unevaluatedItems and unevaluatedProperties are jsonschema's, a set where
# it scans a list: each schema, and a result each fails the same way.
_UNEVALUATED = {
    "items-not-allowed": ({"prefixItems": [{}], "unevaluatedItems": False}, [1, "a", None]),
    "draft-2019-09-items": (
        {"$schema": _D2019, "items": [{}], "unevaluatedItems": False},
        [1, 2],
    ),
    "properties-not-allowed": (
        {"properties": {"a": {}}, "unevaluatedProperties": False},
        {"a": 1, "c": 2, "b": 3},
    ),
    "properties-invalid": (
        {"properties": {"a": {}}, "unevaluatedProperties": {"type": "string"}},
        {"a": 1, "b": 2, "c": "x", "d": 3},
    ),
    "gathered-through-branches": (
        {
            "anyOf": [{"properties": {"a": {}}}, {"properties": {"b": {}}}],
            "if": {"required": ["a"]},
            "then": {"properties": {"t": {}}},
            "unevaluatedProperties": False,
        },
        {"a": 1, "t": 2, "x": 3},
    ),
}


@pytest.mark.parametrize(("schema", "result"), _UNEVALUATED.values(), ids=_UNEVALUATED)
def test_unevaluated_keywords_fail_as_jsonschema_s_own(
    schema: dict[str, Any], result: Any
) -> None:
    counted = read_schema("count", schema).validator
    plain = jsonschema.validators.validator_for(schema)(schema)
    assert _errors(counted, result) == _errors(plain, result) != []


def _errors(validator: Any, result: Any) -> list[tuple[str, list[Any], list[Any]]]:
    return sorted(
        (error.message, list(error.path), list(error.schema_path))
        for error in validator.iter_errors(result)
    )
