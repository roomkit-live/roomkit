"""What reading an output schema counts (RFC §21.2, RMK-2336).

roomkit-rs reads by the same rule: each row pins one rule's count, and the
pair lands on the bound exactly. What a check of a result may spend is in
``tests/tools/test_mcp_check_budget.py``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from roomkit.tools._mcp_output_schema import _check_references, _dialect
from roomkit.tools._mcp_result import check_structured_content
from roomkit.tools._mcp_schema_cost import BASE, PER, gathered

pytest.importorskip("jsonschema")

_D7 = "http://json-schema.org/draft-07/schema#"
_D2019 = "https://json-schema.org/draft/2019-09/schema"
_D2020 = "https://json-schema.org/draft/2020-12/schema"


def _diamond(levels: int) -> dict[str, Any]:
    """*levels* subschemas, each reaching the next twice in place."""
    inner: dict[str, Any] = {}
    for _ in range(levels):
        inner = {"anyOf": [inner, dict(inner)]}
    return inner


# Each schema, and what reading it counts: each subschema writing an
# unevaluated keyword, the subschemas it reaches in place, path by path;
# None where one reaches a cycle.
_COUNTS = {
    "no-gatherer": ({"allOf": [{}, {}]}, 0),
    "a-gatherer-itself-and-what-it-reaches": (
        {"properties": {"p": {"allOf": [{}, True], "unevaluatedProperties": False}}},
        3,
    ),
    "each-keyword-counts": (
        {"allOf": [{}], "unevaluatedProperties": False, "unevaluatedItems": False},
        4,
    ),
    "each-path-counts": ({**_diamond(3), "unevaluatedItems": False}, 15),
    "then-and-else-both-beside-an-if": (
        {"if": {}, "then": {"allOf": [{}, {}]}, "else": {}, "unevaluatedProperties": False},
        6,
    ),
    "then-without-an-if-unread": ({"then": {"allOf": [{}]}, "unevaluatedProperties": False}, 1),
    "every-dependent-schema": (
        {"dependentSchemas": {"a": {}, "b": {"allOf": [{}]}}, "unevaluatedProperties": False},
        4,
    ),
    "not-unfollowed": ({"not": {"allOf": [{}, {}]}, "unevaluatedProperties": False}, 1),
    "what-applies-to-members-unfollowed": (
        {"properties": {"a": {"allOf": [{}]}}, "unevaluatedProperties": {"allOf": [{}]}},
        1,
    ),
    "a-reference-its-target": (
        {"$defs": {"x": {"allOf": [{}]}}, "$ref": "#/$defs/x", "unevaluatedProperties": False},
        3,
    ),
    "a-document-held-one": ({"$ref": _D2020, "unevaluatedProperties": False}, 2),
    # #n lands on the root, which declares n, or on t: the costlier, t.
    "a-dynamic-ref-the-costliest-landing": (
        {
            "$dynamicAnchor": "n",
            "$defs": {"t": {"$dynamicAnchor": "n", "allOf": [{}, {}, {}]}},
            "properties": {"c": {"$dynamicRef": "#n", "unevaluatedProperties": False}},
        },
        5,
    ),
    "a-ref-to-an-anchor-its-target-only": (
        {
            "$defs": {
                "o": {"$id": "https://schemas.invalid/o", "$anchor": "n"},
                "t": {
                    "$id": "https://schemas.invalid/t",
                    "$dynamicAnchor": "n",
                    "allOf": [{}, {}],
                },
            },
            "$ref": "https://schemas.invalid/o#n",
            "unevaluatedProperties": False,
        },
        2,
    ),
    "a-recursive-ref-the-costliest-landing": (
        {
            "$schema": _D2019,
            "$recursiveAnchor": True,
            "allOf": [{}, {}],
            "properties": {"c": {"$recursiveRef": "#", "unevaluatedProperties": False}},
        },
        4,
    ),
    # Read as draft-07, the root has no gatherer; jsonschema checks p as 2020-12.
    "a-nested-dialect-read-with-every-dialect": (
        {
            "$schema": _D7,
            "properties": {
                "p": {"$schema": _D2020, **_diamond(2), "unevaluatedProperties": False}
            },
        },
        7,
    ),
    "a-cycle-reached-in-place": (
        {
            "$defs": {"a": {"allOf": [{"$ref": "#/$defs/a"}]}},
            "properties": {"p": {"$ref": "#/$defs/a", "unevaluatedProperties": False}},
        },
        None,
    ),
    "a-cycle-through-dependent-schemas": (
        {
            "$defs": {"a": {"dependentSchemas": {"x": {"$ref": "#/$defs/a"}}}},
            "properties": {"p": {"$ref": "#/$defs/a", "unevaluatedProperties": False}},
        },
        None,
    ),
    "a-cycle-through-else": (
        {
            "$defs": {"a": {"if": {}, "else": {"$ref": "#/$defs/a"}}},
            "allOf": [{"$ref": "#/$defs/a"}],
            "unevaluatedItems": False,
        },
        None,
    ),
    "a-cycle-through-a-landing": (
        {"$dynamicAnchor": "n", "allOf": [{"$dynamicRef": "#n"}], "unevaluatedProperties": False},
        None,
    ),
    "a-cycle-no-gatherer-reaches": (
        {
            "$defs": {"a": {"allOf": [{"$ref": "#/$defs/a"}]}},
            "properties": {"p": {"$ref": "#/$defs/a"}, "q": {"unevaluatedProperties": False}},
        },
        1,
    ),
}


@pytest.mark.parametrize(("schema", "count"), _COUNTS.values(), ids=_COUNTS)
def test_a_reading_counts_what_its_gatherers_reach(
    schema: dict[str, Any], count: int | None
) -> None:
    assert _gathered(schema) == count


_CYCLE = {"$ref": "#/$defs/cycle", "unevaluatedProperties": False}
_CYCLE_DEFS = {"cycle": {"allOf": [{"$ref": "#/$defs/cycle"}]}}

# Each schema, refused for its gatherer reaching a cycle, and the subschemas
# it reads: the root, the gatherer, the cycle and its member, then the rest.
_READ = {
    "the-subschemas-applied": ({}, 4),
    "not-a-definition": ({"$defs": {"unused": {"allOf": [{}]}}}, 4),
    "not-content-schema": ({"contentSchema": {"allOf": [{}, {}]}}, 4),
    "not-then-or-else-without-if": ({"then": {}, "else": {}}, 4),
    "not-and-what-applies-to-members": (
        {"not": {}, "items": {}, "unevaluatedItems": {"type": "string"}},
        7,
    ),
    "a-landing": (
        {
            "$dynamicAnchor": "n",
            "$defs": {"t": {"$dynamicAnchor": "n"}},
            "properties": {"d": {"$dynamicRef": "#n"}},
        },
        6,
    ),
}


@pytest.mark.parametrize(("written", "read"), _READ.values(), ids=_READ)
def test_a_reading_is_bounded_by_the_subschemas_applied(
    written: dict[str, Any], read: int
) -> None:
    schema = {
        **written,
        "$defs": {**written.get("$defs", {}), **_CYCLE_DEFS},
        "properties": {**written.get("properties", {}), "c": _CYCLE},
    }
    with pytest.raises(RuntimeError) as raised:
        check_structured_content("count", schema, SimpleNamespace(structured_content={}))
    assert str(raised.value) == (
        "Invalid schema for tool count: it is too costly to check"
        f" (more than {BASE + PER * read} subschema applications)"
    )


def read_pair(past: bool) -> dict[str, Any]:
    """A gatherer under a property no result holds, read in 94 subschemas:
    the root, the gatherer, its 39 references to ``many``, ``many``, its 45
    references to ``one``, ``one``, and the gatherer's ``if``, ``then``,
    ``else``, two ``dependentSchemas`` and ``not``.

    It counts itself, 39 x (1 + 1 + 45 x (1 + 1 + 71)) through ``many``, 1
    for its ``true``, then ``if``, ``then``, ``else`` and both dependent
    schemas: 128 200, the bound; ``not`` and ``contentSchema`` count
    nothing. *past* writes a second ``true``: 128 201.
    """
    gatherer = {
        "allOf": [{"$ref": "#/$defs/many"} for _ in range(39)] + [True] * (2 if past else 1),
        "if": {},
        "then": {},
        "else": {},
        "dependentSchemas": {"a": {}, "b": {}},
        "not": {},
        "contentSchema": {},
        "unevaluatedProperties": False,
    }
    return {
        "$defs": {
            "many": {"allOf": [{"$ref": "#/$defs/one"} for _ in range(45)]},
            "one": {"anyOf": [True] * 71},
        },
        "properties": {"p": gatherer},
    }


@pytest.mark.parametrize(
    ("past", "error"),
    [
        (False, None),
        (
            True,
            "Invalid schema for tool count: it is too costly to check"
            " (more than 128200 subschema applications)",
        ),
    ],
    ids=["at-its-bound", "past-its-bound"],
)
def test_a_reading_at_its_bound_passes_and_one_past_it_fails_the_call(
    past: bool, error: str | None
) -> None:
    schema = read_pair(past)
    assert _gathered(schema) == BASE + PER * 94 + past
    checked = SimpleNamespace(structured_content={})
    if error is None:
        check_structured_content("count", schema, checked)
        return
    with pytest.raises(RuntimeError) as raised:
        check_structured_content("count", schema, checked)
    assert str(raised.value) == error


def _gathered(schema: dict[str, Any]) -> int | None:
    _, specification = _dialect("count", schema)
    _, resolver = _check_references(schema, specification)
    return gathered(specification, resolver, schema)
