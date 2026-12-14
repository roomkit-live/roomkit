"""What checking a result may spend (RFC §21.2, RMK-2336).

Python's engine counts its own work and stops at once past its budget,
50 000 steps plus 500 per value of the result, never past 5 000 000: a
shape that makes the check exponential, or amplifies what one keyword does,
fails the call quickly, and an ordinary large result passes. roomkit-rs
counts with its own engine; the two agree far from the budget
(``tests/test_mcp_listing.py``). Past one formula test, the checks past
their budget run on one of 2 000 steps plus 10 per value, so that each
fails in a few milliseconds, read as Draft 7 where they can: jsonschema
checks a schema against its meta-schema faster.
"""

from __future__ import annotations

import re
import tracemalloc
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

from roomkit.tools._mcp_check_budget import check_budget
from roomkit.tools._mcp_output_schema import read_schema
from roomkit.tools._mcp_result import check_structured_content

jsonschema = pytest.importorskip("jsonschema")
referencing = pytest.importorskip("referencing")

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


def _nested_defs(depth: int) -> dict[str, Any]:
    """Objects nested *depth* deep, each under ``b``: a pointer's segments."""
    inner: dict[str, Any] = {}
    for _ in range(depth):
        inner = {"b": inner}
    return inner


# Two resources each referencing the other: the dynamic scope grows by one
# at each, and each item's $dynamicRef walks all of it.
_SCOPE_WALK = {
    "$id": "https://schemas.invalid/a",
    "$dynamicAnchor": "n",
    "properties": {
        "x": {"$ref": "https://schemas.invalid/c"},
        "items": {"items": {"$dynamicRef": "#n"}},
    },
    "$defs": {
        "c": {
            "$id": "https://schemas.invalid/c",
            "properties": {"x": {"$ref": "https://schemas.invalid/a"}},
        }
    },
}


# The same, in 2019-09: each item's $recursiveRef walks the scope.
_RECURSIVE_SCOPE_WALK = {
    "$schema": _D2019,
    "$id": "https://schemas.invalid/a",
    "$recursiveAnchor": True,
    "properties": {
        "x": {"$ref": "https://schemas.invalid/c"},
        "items": {"items": {"$recursiveRef": "#"}},
    },
    "$defs": {
        "c": {
            "$id": "https://schemas.invalid/c",
            "$recursiveAnchor": True,
            "properties": {"x": {"$ref": "https://schemas.invalid/a"}},
        }
    },
}


def _nested_child(depth: int, innermost: dict[str, Any]) -> dict[str, Any]:
    """*innermost*, under ``child``, *depth* deep."""
    for _ in range(depth):
        innermost = {"child": innermost}
    return innermost


def _nested_list(depth: int) -> Any:
    """A list holding a list, *depth* deep."""
    value: Any = 0
    for _ in range(depth):
        value = [value]
    return value


def _scope_walk(item: dict[str, Any]) -> dict[str, Any]:
    """:data:`_SCOPE_WALK`, each item checked against *item*."""
    properties = {**_SCOPE_WALK["properties"], "items": {"items": item}}
    return {**_SCOPE_WALK, "properties": properties}


def _recursive_gathering(levels: int) -> dict[str, Any]:
    """:data:`_RECURSIVE_SCOPE_WALK`, each item reaching *levels* gatherers
    down a chain of $ref to one $recursiveRef: each gathering walks the
    dynamic scope there."""
    chain: dict[str, Any] = {"u0": {"$recursiveRef": "#"}}
    for level in range(1, levels + 1):
        chain[f"u{level}"] = {"$ref": f"#/$defs/u{level - 1}", "unevaluatedProperties": True}
    properties = {
        **_RECURSIVE_SCOPE_WALK["properties"],
        "items": {"items": {"$ref": f"#/$defs/u{levels}"}},
    }
    defs = {**_RECURSIVE_SCOPE_WALK["$defs"], **chain}
    return {**_RECURSIVE_SCOPE_WALK, "properties": properties, "$defs": defs}


def _scope_result(depth: int, items: int, item: dict[str, Any] | None = None) -> dict[str, Any]:
    """*items* items, each *item*, *depth* resources deep."""
    result: dict[str, Any] = {"items": [{**(item or {})} for _ in range(items)]}
    for _ in range(depth):
        result = {"x": result}
    return result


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
            "allOf": [{"properties": {"z": True}} for _ in range(100)],
            "unevaluatedProperties": True,
        },
        {f"k{i}": 0 for i in range(1000)},
    ),
    "errors-each-showing-the-whole-value": (
        {"$schema": _D7, "anyOf": [{"type": "string"} for _ in range(700)]},
        {f"k{i}": i for i in range(1000)},
    ),
    # Each charge below is what alone stops its check.
    "a-subschema-walked-whole-at-each-item": (
        {"$schema": _D7, "items": {f"x-{i}": 0 for i in range(800)}},
        [0] * 100,
    ),
    # Each entry equal to the value but for its last item, the value valid.
    "enum-compared-by-size": (
        {
            "$schema": _D7,
            "enum": [{"k": [*range(199), -j]} for j in range(1, 51)] + [{"k": list(range(200))}],
        },
        {"k": list(range(200))},
    ),
    "errors-written-by-the-length-of-their-message": (
        {"$schema": _D7, "items": {"anyOf": [{"type": "string"}] * 100}},
        [["x" * 200] * 100],
    ),
    "a-false-subschema-showing-the-value-at-each-branch": (
        {"$schema": _D7, "anyOf": [False] * 100},
        list(range(2000)),
    ),
    "an-if-false-showing-the-value-at-each-branch": (
        {"$schema": _D7, "allOf": [{"if": False}] * 100},
        list(range(2000)),
    ),
    # A number shown costs nothing: each false writes an error still. 3 606
    # steps, 366 without the writing, of 2 410.
    "a-false-refusing-a-number-at-each-branch": (
        {"$schema": _D7, "items": {"anyOf": [False] * 20}},
        [0] * 40,
    ),
    # Each error completed again at each level above it.
    "errors-passed-up-a-deep-result": (
        {
            "$schema": _D7,
            "properties": {"child": {"$ref": "#"}, "items": {"items": {"type": "string"}}},
        },
        _nested_child(60, {"items": [0] * 100}),
    ),
    "property-dependencies-walked-at-each-item": (
        {
            "$schema": _D7,
            "items": {"dependencies": {f"p{i}": [f"a{j}" for j in range(50)] for i in range(100)}},
        },
        [{}] * 50,
    ),
    "patterns-matched-against-each-member": (
        {"$schema": _D7, "items": {"patternProperties": {f"^p{i}$": True for i in range(100)}}},
        [{f"k{j}": 0 for j in range(20)}] * 50,
    ),
    "a-pointer-followed-segment-by-segment-at-each-item": (
        {
            "$defs": {"a": _nested_defs(50)},
            "items": {"$ref": "#/$defs/a" + "/b" * 50},
        },
        [0] * 100,
    ),
    "a-dynamic-scope-walked-at-each-item": (_SCOPE_WALK, _scope_result(20, 100)),
    "a-recursive-scope-walked-at-each-item": (_RECURSIVE_SCOPE_WALK, _scope_result(20, 100)),
    # A gathering looks up again each reference the check followed, for a
    # member nothing there evaluates.
    "a-gathering-following-a-pointer-at-each-item": (
        {
            "$defs": {"a": _nested_defs(50)},
            "items": {"$ref": "#/$defs/a" + "/b" * 50, "unevaluatedProperties": True},
        },
        [{"k": 0} for _ in range(10)],
    ),
    "a-gathering-walking-the-dynamic-scope-at-each-item": (
        _scope_walk({"$dynamicRef": "#n", "unevaluatedProperties": True}),
        _scope_result(20, 10, {"k": 0}),
    ),
    # 3 139 steps, 2 095 without the walks the gatherings take, of 2 580.
    "a-gathering-following-a-recursive-ref-at-each-item": (
        _recursive_gathering(3),
        _scope_result(50, 3, {"k": 0}),
    ),
    # Each verdict kept for a gathering names the dynamic scope it holds in.
    "verdicts-kept-in-a-deep-dynamic-scope": (
        _scope_walk({"allOf": [{"title": "x"}] * 20, "unevaluatedProperties": True}),
        _scope_result(60, 4, {"k": 0}),
    ),
    # Subschemas with nothing to check, each applied: a validator built.
    "empty-subschemas-applied-at-each-item": (
        {"$schema": _D7, "items": {"allOf": [{}] * 200}},
        [0] * 10,
    ),
    # One string searched again and again: each search scans it whole.
    "a-long-string-searched-by-each-pattern": (
        {"allOf": [{"pattern": "b$"}] * 100},
        "b" * 10_000,
    ),
    # Each property escape compiles to a few KiB of ranges, counted: one
    # pattern of them is within the budget uncounted.
    "a-pattern-of-property-escapes": (
        {"$schema": _D7, "items": {"patternProperties": {"\\p{L}" * 64: True}}},
        [{"k": 0}],
    ),
    # More patterns than re keeps: each is compiled once per check, counted.
    "more-patterns-than-re-keeps": (
        {
            "$schema": _D7,
            "items": {"patternProperties": {f"^{i:06d}{'a' * 200}$": True for i in range(600)}},
        },
        [{"k": 0}],
    ),
}

# An invalid result whose error's text runs past a budget of its own, or
# nests deeper than pprint writes: the subschema, its value and the message
# they show alone.
_TEXT_PAST_ITS_BUDGET = {
    # The subschema it failed, every property shown.
    "an-error-showing-a-wide-schema": (
        {
            "$schema": _D7,
            "properties": {f"p{i}": {"description": "x" * 400} for i in range(200)},
            "required": ["missing"],
        },
        {},
        "'missing' is a required property",
    ),
    # A string pprint wraps word by word.
    "an-error-showing-a-string-of-many-words": (
        {"$schema": _D7, "properties": {"p": {"description": "a " * 4000, "type": "string"}}},
        {"p": 0},
        "0 is not of type 'string'",
    ),
    # Each level's text built again at each level above it.
    "an-error-showing-a-value-nested-deep": (
        {"$schema": _D7, "properties": {"p": {"type": "string"}}},
        {"p": _nested_list(100)},
        f"{_nested_list(100)!r} is not of type 'string'",
    ),
    "an-error-showing-a-value-deeper-than-pprint-writes": (
        {"$schema": _D7, "properties": {"p": {"type": "string"}}},
        {"p": _nested_list(600)},
        f"{_nested_list(600)!r} is not of type 'string'",
    ),
}


@pytest.mark.usefixtures("small_check_budget")
@pytest.mark.parametrize(("schema", "result"), _PAST_ITS_BUDGET.values(), ids=_PAST_ITS_BUDGET)
def test_a_check_past_its_budget_fails_the_call(schema: dict[str, Any], result: Any) -> None:
    with pytest.raises(RuntimeError) as raised:
        check_structured_content("count", schema, SimpleNamespace(structured_content=result))
    assert str(raised.value).startswith(_TOO_COSTLY)


@pytest.mark.parametrize(
    ("schema", "result", "shown"),
    [
        (
            {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
            {"n": "one"},
            "Failed validating 'type' in schema['properties']['n']",
        ),
        (
            {
                "$defs": {"n": {"items": {"type": "string"}}},
                "properties": {"n": {"$ref": "#/$defs/n"}},
            },
            {"n": ["x", 1]},
            "On instance['n'][1]",
        ),
        (
            {"if": {"required": ["a"]}, "then": {"properties": {"b": {"maximum": 1}}}},
            {"a": 1, "b": 2},
            "in schema['then']['properties']['b']",
        ),
        (
            {
                "properties": {"n": {"not": {"$ref": "#n"}}},
                "$defs": {"n": {"$dynamicAnchor": "n"}},
            },
            {"n": "x"},
            "'x' should not be valid under {'$ref': '#n'}",
        ),
        # A failed union shows the error best_match finds in its context,
        # which keeps only what it reads (RMK-2616).
        (
            {"anyOf": [{"properties": {"p": {"items": {"required": ["a"]}}}}, {"type": "string"}]},
            {"p": [{"a": 1}, {}]},
            "'a' is a required property",
        ),
        (
            {
                "anyOf": [
                    {"type": "string"},
                    {"properties": {"a": {"type": "string"}}},
                    {"properties": {"b": {"properties": {"c": {"type": "string"}}}}},
                ]
            },
            {"a": 1, "b": {"c": 1}},
            "On instance['b']['c']",
        ),
        (
            {"properties": {"v": {"oneOf": [{"type": "string"}, {"type": "number"}]}}},
            {"v": None},
            "None is not valid under any of the given schemas",
        ),
        (
            {
                "oneOf": [
                    {"anyOf": [{"required": ["a"]}, {"properties": {"b": {"maximum": 1}}}]},
                    {"type": "array"},
                ]
            },
            {"b": 2},
            "2 is greater than the maximum of 1",
        ),
    ],
    ids=[
        "a-member",
        "an-item-through-a-reference",
        "a-condition",
        "a-subschema-named",
        "a-union-s-deepest-error",
        "a-union-s-last-branch-deepest",
        "a-union-s-errors-rating-the-same",
        "a-union-in-a-union",
    ],
)
def test_an_invalid_result_shows_its_error_as_jsonschema_writes_it(
    schema: dict[str, Any], result: Any, shown: str
) -> None:
    error = jsonschema.exceptions.best_match(
        jsonschema.Draft202012Validator(schema).iter_errors(result)
    )
    with pytest.raises(RuntimeError) as raised:
        check_structured_content("count", schema, SimpleNamespace(structured_content=result))
    assert str(raised.value) == f"Invalid structured content returned by tool count: {error}"
    assert shown in str(raised.value)


@pytest.mark.parametrize("union", ["anyOf", "oneOf"])
def test_a_failed_union_holds_no_more_as_it_fails_more(union: str) -> None:
    """A failed union keeps, of its branches' errors, the two the error shown
    reads: what a check holds does not grow with the errors it writes, where
    it held them all, gigabytes for a large result (RMK-2616)."""
    schema = {union: [{"properties": {"p": {"items": {"allOf": [{"required": ["a"]}] * 10}}}}]}

    def check(items: int) -> None:
        result = SimpleNamespace(structured_content={"p": [{}] * items})
        with pytest.raises(RuntimeError, match="Invalid structured content"):
            check_structured_content("count", schema, result)

    check(1)  # What a schema's first check builds is no error.
    # Holding the 2,000 errors took about 7 MB.
    assert _traced_peak(lambda: check(200)) < 2_000_000


def test_a_check_holds_no_more_verdicts_than_its_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    """A check keeps the most recent verdicts its gatherings read, up to a
    bound: what it holds stops growing with the values it checks, where it
    kept them all, 400 MB for a large result (RMK-2616)."""
    monkeypatch.setattr("roomkit.tools._mcp_check_budget.KEPT_AT_MOST", 500)
    parts = [{"type": "object"} for _ in range(20)]
    schema = {"properties": {"p": {"items": {"allOf": parts, "unevaluatedProperties": False}}}}

    def check(items: int) -> None:
        result = SimpleNamespace(structured_content={"p": [{} for _ in range(items)]})
        check_structured_content("count", schema, result)

    check(1)  # What a schema's first check builds is no verdict.
    # Keeping the 4,000 verdicts took about 0.8 MB.
    assert _traced_peak(lambda: check(200)) < 300_000


def _traced_peak(run: Callable[[], None]) -> int:
    """The most memory *run* held at once, beyond what was held before it."""
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    try:
        before = tracemalloc.get_traced_memory()[0]
        run()
        return tracemalloc.get_traced_memory()[1] - before
    finally:
        if not tracing:
            tracemalloc.stop()


@pytest.mark.usefixtures("small_check_budget")
@pytest.mark.parametrize(
    ("schema", "result", "message"), _TEXT_PAST_ITS_BUDGET.values(), ids=_TEXT_PAST_ITS_BUDGET
)
def test_an_error_whose_text_runs_past_its_budget_shows_its_message_alone(
    schema: dict[str, Any], result: Any, message: str
) -> None:
    with pytest.raises(RuntimeError) as raised:
        check_structured_content("count", schema, SimpleNamespace(structured_content=result))
    assert str(raised.value) == f"Invalid structured content returned by tool count: {message}"


def test_a_long_string_failing_its_type_fails_as_invalid() -> None:
    # Its message, about 4 MB, and its text, take more than the 50 200 steps
    # of a result of two values to write: the result is invalid all the same.
    long = "x" * 4_000_000
    with pytest.raises(RuntimeError) as raised:
        check_structured_content(
            "count",
            {"properties": {"p": {"type": "integer"}}},
            SimpleNamespace(structured_content={"p": long}),
        )
    assert str(raised.value) == (
        f"Invalid structured content returned by tool count: {long!r} is not of type 'integer'"
    )


@pytest.mark.parametrize(
    ("result", "budget"),
    [({"a": [1]}, 51_500), (list(range(9_898)), 4_999_500), (list(range(60_000)), 5_000_000)],
    ids=["three-values", "below-the-cap", "past-the-cap"],
)
def test_the_budget_is_50_000_steps_plus_500_per_value_up_to_5_000_000(
    result: Any, budget: int
) -> None:
    with check_budget(result) as limit:
        assert limit == budget


def test_a_list_of_a_large_tagged_union_is_checked() -> None:
    # 103 000 steps for 401 values: each item tries the variants one by one,
    # those before its own and, under oneOf, those after it (RMK-2618).
    variants = [
        {
            "type": "object",
            "properties": {"kind": {"const": f"v{i}"}, **{f: {"type": "string"} for f in "abc"}},
            "required": ["kind"],
            "additionalProperties": False,
        }
        for i in range(40)
    ]
    defs = {f"v{i}": variant for i, variant in enumerate(variants)}
    union = {"oneOf": [{"$ref": f"#/$defs/{name}"} for name in defs]}
    events = [{"kind": f"v{i % 40}", "a": "x", "b": "y", "c": "z"} for i in range(80)]
    schema = {"$defs": defs, "properties": {"events": {"type": "array", "items": union}}}
    check_structured_content(
        "count", schema, SimpleNamespace(structured_content={"events": events})
    )


def test_a_check_past_its_budget_names_it() -> None:
    schema = {"$defs": _diamonds(14), "$ref": "#/$defs/l0"}
    with pytest.raises(RuntimeError) as raised:
        check_structured_content("count", schema, SimpleNamespace(structured_content={"a": [1]}))
    assert str(raised.value) == f"{_TOO_COSTLY} (more than 51500 validation steps)"


@pytest.mark.usefixtures("small_check_budget")
def test_a_check_s_budget_ends_with_it() -> None:
    reading = read_schema("count", {"$defs": _diamonds(10), "$ref": "#/$defs/l0"})
    with pytest.raises(RuntimeError, match=_TOO_COSTLY):
        check_structured_content("count", {}, SimpleNamespace(structured_content={}), reading)
    # Outside a check, its validator counts nothing.
    assert reading.validator.is_valid({})


@pytest.mark.parametrize("dialect", [_D2019, _D2020])
def test_a_check_searches_no_pattern_through_re_s_cache(
    dialect: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # re keeps 512 patterns: each keyword and gathering searching one
    # searches it compiled once for the check, never through re.search.
    schema = {
        "$schema": dialect,
        "properties": {"p": {"pattern": "^a"}},
        "patternProperties": {"^x": {}},
        "additionalProperties": {"type": "integer"},
        "allOf": [{"patternProperties": {"^y": {}}}],
        "unevaluatedProperties": False,
    }
    reading = read_schema("count", schema)
    searched: list[str] = []
    search = re.search

    def counted(pattern: Any, string: str, flags: int = 0) -> Any:
        searched.append(pattern)
        return search(pattern, string, flags)

    monkeypatch.setattr(re, "search", counted)
    result = SimpleNamespace(structured_content={"p": "b", "xa": 1, "ya": 2, "z": 3})
    with pytest.raises(RuntimeError) as raised:
        check_structured_content("count", schema, result, reading)
    assert searched == []
    assert str(raised.value).startswith("Invalid structured content returned by tool count")


def test_an_invalid_result_missing_many_properties_fails_as_invalid() -> None:
    schema = {"required": [f"p{i}" for i in range(1000)]}
    with pytest.raises(RuntimeError) as raised:
        check_structured_content("count", schema, SimpleNamespace(structured_content={}))
    assert str(raised.value).startswith(
        "Invalid structured content returned by tool count: 'p0' is a required property"
    )


def test_a_check_crawls_no_schema_again(monkeypatch: pytest.MonkeyPatch) -> None:
    # A dynamic reference walks the dynamic scope, an anchor looked up at
    # each entry: in a registry crawled once, never crawled again.
    schema = {
        "$id": "https://schemas.invalid/root",
        "$ref": "https://json-schema.org/draft/2020-12/schema",
        "$defs": {f"d{i}": {"type": "string"} for i in range(20)},
    }
    reading = read_schema("count", schema)
    crawled: list[Any] = []
    subresources = referencing.Resource.subresources

    def counted(resource: Any) -> Any:
        crawled.append(resource)
        return subresources(resource)

    monkeypatch.setattr(referencing.Resource, "subresources", counted)
    result = SimpleNamespace(structured_content={"properties": {f"p{j}": {} for j in range(5)}})
    check_structured_content("count", schema, result, reading)
    assert crawled == []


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
        [{**{f"f{j}": j for j in range(6)}, "kind": f"k{i % 4}"} for i in range(100)],
    ),
    "a-strict-array-gathered-once": (
        {"prefixItems": [{}], "contains": True, "unevaluatedItems": False},
        [0] * 5000,
    ),
    "a-strict-object-gathered-once": (
        {"additionalProperties": {"type": "integer"}, "unevaluatedProperties": False},
        {f"k{i}": i for i in range(3000)},
    ),
    "patterns-on-many-short-strings": (
        {
            "items": {
                "properties": {
                    "id": {"pattern": "^[a-z]+-[0-9]+$"},
                    "email": {"pattern": "^[^@]+@[^@]+$"},
                },
                "patternProperties": {"^x-": {"type": "string"}},
            }
        },
        [
            {"id": f"item-{i}", "email": f"user{i}@example.invalid", "x-n": "v"}
            for i in range(1000)
        ],
    ),
    "a-pattern-on-a-long-string": ({"pattern": "b$"}, "b" * 4_000_000),
}


@pytest.mark.parametrize(("schema", "result"), _WITHIN_ITS_BUDGET.values(), ids=_WITHIN_ITS_BUDGET)
def test_an_ordinary_large_result_passes(schema: dict[str, Any], result: Any) -> None:
    check_structured_content("count", schema, SimpleNamespace(structured_content=result))


# unevaluatedItems and unevaluatedProperties are jsonschema's, a set where
# it scans a list, and what searches a pattern searches with the check's:
# each schema, and a result the check fails as jsonschema does.
_AS_JSONSCHEMA = {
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
    "pattern": ({"items": {"pattern": "^a"}}, ["ab", "b", 3]),
    "pattern-properties": (
        {"patternProperties": {"^a": {"type": "string"}, "b$": {"type": "integer"}}},
        {"ab": 1, "cb": "x", "z": 0},
    ),
    "additional-properties-past-the-patterns": (
        {"properties": {"p": {}}, "patternProperties": {"^x": {}}, "additionalProperties": False},
        {"p": 1, "xa": 2, "y": 3, "z": 4},
    ),
    "gathered-by-pattern": (
        {"patternProperties": {"^x": {}}, "unevaluatedProperties": False},
        {"xa": 1, "b": 2},
    ),
    "draft-2019-09-gathered-by-pattern": (
        {"$schema": _D2019, "patternProperties": {"^x": {}}, "unevaluatedProperties": False},
        {"xa": 1, "b": 2},
    ),
}


@pytest.mark.parametrize(("schema", "result"), _AS_JSONSCHEMA.values(), ids=_AS_JSONSCHEMA)
def test_a_check_fails_as_jsonschema_s_own(schema: dict[str, Any], result: Any) -> None:
    counted = read_schema("count", schema).validator
    plain = jsonschema.validators.validator_for(schema)(schema)
    with check_budget(result):
        errors = _errors(counted, result)
    assert errors == _errors(plain, result) != []


def _errors(validator: Any, result: Any) -> list[tuple[str, list[Any], list[Any]]]:
    return sorted(
        (error.message, list(error.path), list(error.schema_path))
        for error in validator.iter_errors(result)
    )
