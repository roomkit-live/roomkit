"""What a check keeps for the gatherings of what was evaluated (RFC §21.2,
RMK-2614): ``unevaluatedProperties`` and ``unevaluatedItems`` read whether a
value satisfied a subschema where the check applied it, so a closed model
nested in itself costs a check once per value, not twice per level.

The models roomkit-rs checks too, what each dialect evaluates and where a
dynamic reference lands are in the conformance scenarios
(``an-output-schema-of-a-recursive-closed-model-…``,
``an-output-schema-closing-counts-…``,
``an-output-schema-dynamic-reference-lands-…``).
"""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from roomkit.tools._mcp_result import check_structured_content

pytest.importorskip("jsonschema")

_BASE = {"$ref": "#/$defs/base"}
_NOT_HELD = {"$ref": "https://elsewhere.invalid/document"}
_INVALID = "^Invalid structured content returned by tool count"
_D2019 = "https://json-schema.org/draft/2019-09/schema"


def _check(schema: dict[str, Any], result: dict[str, Any]) -> None:
    check_structured_content("count", schema, SimpleNamespace(structured_content=result))


def _closed(node: dict[str, Any]) -> dict[str, Any]:
    """A model closed at each node, *node* reaching the base that holds one."""
    base = {"type": "object", "properties": {"child": {"$ref": "#/$defs/node"}}}
    closed = {**node, "unevaluatedProperties": False}
    return {"$defs": {"node": closed, "base": base}, "$ref": "#/$defs/node"}


def _chain(depth: int, last: dict[str, Any]) -> dict[str, Any]:
    """*last*, under *depth* nodes."""
    for _ in range(depth):
        last = {"child": last}
    return last


@pytest.mark.parametrize(
    "node",
    [
        {"anyOf": [{"type": "string"}, _BASE]},
        {"anyOf": [_BASE, {**_BASE, "properties": {"other": True}}]},
        {"oneOf": [{"type": "string"}, _BASE]},
        {"if": _BASE, "else": False},
    ],
    ids=["any-of", "any-of-two-holding-nodes", "one-of", "if"],
)
def test_a_closed_model_is_checked_however_deep_it_nests(node: dict[str, Any]) -> None:
    _check(_closed(node), _chain(20, {}))
    with pytest.raises(RuntimeError, match=_INVALID):
        _check(_closed(node), _chain(5, {"extra": 1}))


@pytest.mark.parametrize(
    "node",
    [{"allOf": [_BASE]}, {"anyOf": [{"type": "string"}, _BASE]}],
    ids=["all-of", "any-of"],
)
def test_a_closed_model_costs_as_little_past_the_verdicts_a_check_keeps(
    node: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A check keeps its most recent verdicts only (RMK-2616); a gathering
    # reads those of what was applied to its own value, kept just before it.
    # One that stopped keeping past its bound doubled the levels above it.
    monkeypatch.setattr("roomkit.tools._mcp_check_budget.KEPT_AT_MOST", 4)
    _check(_closed(node), _chain(40, {}))


def test_a_result_nests_as_deep_as_the_engine_goes() -> None:
    # About 327 and 163 levels in CPython's 1 000 frames: two a level where a
    # reference applies the model, and four where an allOf extends its base.
    optional = {"type": "object", "properties": {"child": {"$ref": "#"}}}
    _check(optional, _chain(250, {}))
    _check(_closed({"allOf": [_BASE]}), _chain(130, {}))


@pytest.mark.parametrize("keyword", ["allOf", "anyOf", "oneOf"])
def test_a_result_nests_through_a_union_as_deep_as_through_an_all_of(keyword: str) -> None:
    # About 196 levels in CPython's 1 000 frames through each: a union that
    # kept its context in a frame of its own stopped at 163 (RMK-2616).
    level = {"type": "object", "properties": {"child": {"$ref": "#/$defs/level"}}}
    _check({"$defs": {"level": {keyword: [level]}}, "$ref": "#/$defs/level"}, _chain(185, {}))


class _Walked(dict[str, Any]):
    """An object counting the times its members are walked."""

    walks = 0

    def __iter__(self) -> Iterator[str]:
        self.walks += 1
        return super().__iter__()


def test_a_closing_walks_the_members_only_where_it_reads_them() -> None:
    # Once for the members left, not at each subschema it looks into: what a
    # walk of 10 000 members takes is counted nowhere else.
    result = _Walked({"k": 0})
    _check({"allOf": [{"title": "x"}] * 100, "unevaluatedProperties": True}, result)
    assert result.walks < 10


@pytest.mark.usefixtures("small_check_budget")
def test_a_model_closed_before_it_extends_its_base_costs_no_more() -> None:
    # 1 095 steps of 2 210; 12 265 where the closing runs as it is written,
    # first, and applies the base before the allOf does.
    _check(_closed({"unevaluatedProperties": False, "allOf": [_BASE]}), _chain(20, {}))


def test_closed_lists_are_checked_however_deep_they_nest() -> None:
    pair = {"type": "array", "prefixItems": [{"$ref": "#/$defs/list"}]}
    closed = {"allOf": [{"$ref": "#/$defs/pair"}], "unevaluatedItems": False}
    schema = {
        "$defs": {"list": closed, "pair": pair},
        "properties": {"list": {"$ref": "#/$defs/list"}},
    }
    nested: list[Any] = []
    broken: list[Any] = [[], "extra"]
    for _ in range(20):
        nested, broken = [nested], [broken]
    _check(schema, {"list": nested})
    with pytest.raises(RuntimeError, match=_INVALID):
        _check(schema, {"list": broken})


def _resource(name: str, needs: str, reaches: str) -> dict[str, Any]:
    """A resource whose ``n`` requires *needs*: ``round`` reaches ``via`` in
    the resource *reaches*, ``via`` reaches ``last`` there, and ``last`` the
    leaf."""
    return {
        "$id": f"https://schemas.invalid/{name}",
        "$defs": {
            "n": {"$dynamicAnchor": "n", "required": [needs]},
            "round": {"$ref": f"{reaches}#/$defs/via"},
            "via": {"$ref": f"{reaches}#/$defs/last"},
            "last": {"$ref": "leaf"},
        },
    }


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("a#/$defs/last", "b#/$defs/last"),
        ("a#/$defs/via", "b#/$defs/via"),
        ("a#/$defs/round", "b#/$defs/via"),
    ],
    ids=["through-one-resource-each", "through-both-in-another-order", "through-one-twice"],
)
def test_a_verdict_is_read_only_where_its_dynamic_references_land_alike(
    first: str, second: str
) -> None:
    # The leaf evaluates x where the n of the outermost resource holds: a's
    # holds, b's does not. anyOf never applies that subschema itself, p being
    # enough for it: only the closing does, at each way to the leaf.
    leaf = {
        "$id": "https://schemas.invalid/leaf",
        "$defs": {"n": {"$dynamicAnchor": "n"}},
        "anyOf": [{"properties": {"p": True}}, {"$dynamicRef": "#n", "properties": {"x": True}}],
        "unevaluatedProperties": False,
    }
    schema = {
        "$id": "https://schemas.invalid/root",
        "$defs": {"a": _resource("a", "p", "b"), "b": _resource("b", "q", "a"), "leaf": leaf},
    }
    result = {"p": 1, "x": 1}
    _check({**schema, "$ref": first}, result)
    with pytest.raises(RuntimeError, match=r"Unevaluated properties are not allowed \('x'"):
        _check({**schema, "$ref": second}, result)
    _check({**schema, "oneOf": [{"$ref": first}, {"$ref": second}]}, result)
    _check({**schema, "oneOf": [{"$ref": second}, {"$ref": first}]}, result)


def test_a_verdict_is_read_only_in_its_dialect() -> None:
    # 2019-09 reads no $dynamicRef: there alone, the second branch holds and
    # evaluates x.
    never = {"$dynamicRef": "#/$defs/never", "properties": {"x": True}}
    closed = {"anyOf": [{"properties": {"p": True}}, never], "unevaluatedProperties": False}
    defs = {"closed": closed, "never": False}
    here = {"$ref": "#/$defs/closed"}
    in_2019 = {"$schema": _D2019, "allOf": [here]}
    result = {"p": 1, "x": 1}
    _check({"$defs": defs, **in_2019, "$schema": _D2019}, result)
    with pytest.raises(RuntimeError, match=r"Unevaluated properties are not allowed \('x'"):
        _check({"$defs": defs, **here}, result)
    _check({"$defs": defs, "oneOf": [in_2019, here]}, result)
    _check({"$defs": defs, "oneOf": [here, in_2019]}, result)


@pytest.mark.parametrize(
    "schema",
    [
        {"properties": {"a": True}, "anyOf": [{}, _NOT_HELD], "unevaluatedProperties": False},
        {"anyOf": [{"properties": {"a": True}}, _NOT_HELD], "unevaluatedProperties": False},
        {
            "properties": {
                "a": {"items": True, "anyOf": [{}, _NOT_HELD], "unevaluatedItems": False}
            }
        },
    ],
    ids=["a-member-evaluated-beside", "a-member-evaluated-by-a-branch-before", "items"],
)
def test_a_closing_looks_no_further_once_everything_is_evaluated(schema: dict[str, Any]) -> None:
    # The document the other branch names is not held: reaching it fails.
    _check(schema, {"a": [1]})
