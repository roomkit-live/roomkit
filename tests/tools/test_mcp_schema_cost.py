"""What reading an output schema counts (RFC §21.2, RMK-2336).

roomkit-rs reads by the same rule: each row pins one rule's count, and the
pair lands on the bound exactly. What a check of a result may spend is in
``tests/tools/test_mcp_check_budget.py``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

from roomkit.tools._mcp_output_schema import _check_references, _dialect, read_schema
from roomkit.tools._mcp_result import check_structured_content
from roomkit.tools._mcp_schema_cost import (
    AGAIN,
    BASE,
    PER,
    applied_again,
    count,
    too_costly_to_read,
)
from roomkit.tools._mcp_schema_graph import Graph, read_graph

jsonschema = pytest.importorskip("jsonschema")
referencing = pytest.importorskip("referencing")

_D4 = "http://json-schema.org/draft-04/schema#"
_D7 = "http://json-schema.org/draft-07/schema#"
_D2019 = "https://json-schema.org/draft/2019-09/schema"
_D2020 = "https://json-schema.org/draft/2020-12/schema"
_D3 = "http://json-schema.org/draft-03/schema"


def _diamond(levels: int) -> dict[str, Any]:
    """*levels* subschemas, each reaching the next twice in place: a tree,
    as a schema read from JSON is, no object written twice."""
    if levels == 0:
        return {}
    return {"anyOf": [_diamond(levels - 1), _diamond(levels - 1)]}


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
    # The gathering counts the meta-schema one; compiling it weighs the 123
    # objects it and its vocabularies hold.
    "a-document-held-one": ({"$ref": _D2020, "unevaluatedProperties": False}, 2 + 123),
    # #n resolves to the root, which declares n, or lands on t, a document
    # of its own declaring it too: the costlier, t (2 for the root alone).
    # 1 + max(1, 1 + 3), then the walk's 2: the anchor name the root's scope
    # binds, and the resource searched resolving the reference.
    "a-dynamic-ref-the-costliest-landing": (
        {
            "$dynamicAnchor": "n",
            "$defs": {
                "t": {
                    "$id": "https://schemas.invalid/t",
                    "$dynamicAnchor": "n",
                    "allOf": [{}, {}, {}],
                }
            },
            "properties": {"c": {"$dynamicRef": "#n", "unevaluatedProperties": False}},
        },
        7,
    ),
    # t, under a keyword no dialect knows, is no declarer: 1 + 1, not 5; then
    # the walk's 2, as above.
    "a-declarer-under-an-unknown-keyword-unsearched": (
        {
            "$dynamicAnchor": "n",
            "x-hidden": {
                "t": {
                    "$id": "https://schemas.invalid/t",
                    "$dynamicAnchor": "n",
                    "allOf": [{}, {}, {}],
                }
            },
            "properties": {"c": {"$dynamicRef": "#n", "unevaluatedProperties": False}},
        },
        4,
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
        5,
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
    # Whatever keyword holds it: a dialect jsonschema may switch to.
    "a-dialect-written-anywhere-read-with-every-dialect": (
        {
            "$schema": _D7,
            "x-dialect": {"$schema": _D2020},
            "properties": {"p": {**_diamond(2), "unevaluatedProperties": False}},
        },
        7,
    ),
    # No gathering follows dependencies, read with every dialect or not.
    "dependencies-unfollowed": (
        {
            "properties": {"z": {"$schema": _D7}},
            "dependencies": {"a": {"allOf": [{}, {}]}},
            "unevaluatedProperties": False,
        },
        1,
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
    "else-without-an-if-no-cycle": (
        {
            "$defs": {"a": {"else": {"$ref": "#/$defs/a"}}},
            "allOf": [{"$ref": "#/$defs/a"}],
            "unevaluatedItems": False,
        },
        3,
    ),
    # The reference's target is o; it may land on the root, the gatherer.
    "a-cycle-through-a-landing": (
        {
            "$defs": {"o": {"$id": "https://schemas.invalid/o", "$dynamicAnchor": "n"}},
            "$dynamicAnchor": "n",
            "allOf": [{"$dynamicRef": "https://schemas.invalid/o#n"}],
            "unevaluatedProperties": False,
        },
        None,
    ),
    "a-cycle-no-gatherer-reaches": (
        {
            "$defs": {"a": {"allOf": [{"$ref": "#/$defs/a"}]}},
            "properties": {"p": {"$ref": "#/$defs/a"}, "q": {"unevaluatedProperties": False}},
        },
        1,
    ),
    # A reference into another document resolves there: a $ref to a's n
    # names a's subschema, though the root declares n too, and comes back
    # to no gatherer.
    "a-ref-to-another-document-s-dynamic-anchor-no-cycle": (
        {
            "$id": "https://schemas.invalid/root",
            "$defs": {
                "a": {
                    "$id": "https://schemas.invalid/a",
                    "$defs": {"na": {"$dynamicAnchor": "n"}},
                }
            },
            "$dynamicAnchor": "n",
            "$ref": "https://schemas.invalid/a#n",
            "unevaluatedItems": False,
        },
        3,
    ),
}


@pytest.mark.parametrize(("schema", "count"), _COUNTS.values(), ids=_COUNTS)
def test_a_reading_counts_what_its_gatherers_reach(
    schema: dict[str, Any], count: int | None
) -> None:
    assert _counted(schema) == count


def _uri(name: str) -> str:
    return f"https://schemas.invalid/{name}"


def _resources(levels: int, gathering: bool = False) -> dict[str, Any]:
    """Two resources at each level below the first, each applying both of
    the next level's: jsonschema-rs compiles a resource at level i once for
    each of the 2 ** (i - 1) scopes reaching it."""
    defs: dict[str, Any] = {}
    for level in range(levels + 1):
        for side in "ab":
            resource: dict[str, Any] = {"$id": _uri(f"{side}{level}")}
            if level < levels:
                resource["allOf"] = [{"$ref": f"a{level + 1}"}, {"$ref": f"b{level + 1}"}]
            if gathering:
                resource["unevaluatedProperties"] = False
            defs[f"{side}{level}"] = resource
    return {"$id": _uri("root"), "$defs": defs, "$ref": "a0"}


def _holding(written: dict[str, Any], levels: int = 2) -> dict[str, Any]:
    """*levels* levels of resources two by two, the last two each writing
    *written*: each compiled once per scope reaching it."""
    schema = _resources(levels)
    for side in "ab":
        schema["$defs"][f"{side}{levels}"].update(written)
    return schema


def _related(*pairs: tuple[str, str]) -> dict[str, Any]:
    """A resource for each name, each referencing those *pairs* relate it to;
    the root references the first."""
    names = list(dict.fromkeys(name for pair in pairs for name in pair))
    defs = {
        name: {
            "$id": _uri(name),
            "properties": {to: {"$ref": to} for of, to in pairs if of == name},
        }
        for name in names
    }
    return {"$id": _uri("root"), "$ref": names[0], "$defs": defs}


def _anchored(first: str, levels: int = 1) -> dict[str, Any]:
    """A ``$ref`` naming o's ``$dynamicAnchor``, written in m, which the
    root reaches straight and through x, x declaring that anchor too; the
    root's property *first* written first. o applies resources two by two
    over *levels* levels below the first."""
    defs = _resources(levels)["$defs"]
    defs["x"] = {"$id": _uri("x"), "$dynamicAnchor": "n", "properties": {"c": {"$ref": "m"}}}
    defs["m"] = {"$id": _uri("m"), "properties": {"d": {"$ref": "o#n"}}}
    diamond = [{"$ref": "a0"}, {"$ref": "b0"}]
    defs["o"] = {"$id": _uri("o"), "$dynamicAnchor": "n", "allOf": diamond}
    straight, through = {"$ref": "m"}, {"$ref": "x"}
    properties = {"m": straight, "x": through} if first == "m" else {"x": through, "m": straight}
    return {"$id": _uri("root"), "$defs": defs, "properties": properties}


def _compared(names: int, references: int) -> dict[str, Any]:
    """A resource h declaring *names* dynamic anchors, a0 first, and writing
    *references* ``$dynamicRef: "#a0"``, each landing on the root, which
    declares a0 too."""
    resource = {
        "$id": "h",
        "$defs": {f"d{at}": {"$dynamicAnchor": f"a{at}"} for at in range(names)},
        "properties": {f"p{at}": {"$dynamicRef": "#a0"} for at in range(references)},
    }
    return {
        "$id": _uri("root"),
        "$dynamicAnchor": "a0",
        "$defs": {"h": resource},
        "properties": {"h": {"$ref": "h"}},
    }


def _meta(resources: int, keyword: str = "$ref") -> dict[str, Any]:
    """*resources* resources, each naming the 2020-12 meta-schema by
    *keyword*, the root referencing each."""
    defs = {f"r{at}": {"$id": _uri(f"r{at}"), keyword: _D2020} for at in range(resources)}
    properties = {f"p{at}": {"$ref": f"r{at}"} for at in range(resources)}
    return {"$id": _uri("root"), "$defs": defs, "properties": properties}


def _twice(
    x: dict[str, Any], others: dict[str, Any] | None = None, dialect: str = _D2020
) -> dict[str, Any]:
    """The resource *x*, referenced from a and from b: compiled in two
    scopes; *others* beside it."""
    defs = {
        "a": {"$id": "a", "properties": {"x": {"$ref": "x"}}},
        "b": {"$id": "b", "properties": {"x": {"$ref": "x"}}},
        "x": x,
        **(others or {}),
    }
    return {
        "$schema": dialect,
        "$id": _uri("root"),
        "properties": {"p": {"$ref": "a"}, "r": {"$ref": "b"}},
        "definitions" if dialect == _D7 else "$defs": defs,
    }


def _named_through_the_root(x: dict[str, Any]) -> dict[str, Any]:
    """A resource a applying *x*, and naming it again through the root's
    document; t, a resource of its own."""
    resource = {
        "$id": "a",
        "properties": {"x": x, "y": {"$ref": _uri("root") + "#/$defs/a/properties/x"}},
    }
    t = {"$id": "t", "properties": {"q": {"type": "string"}}}
    return {"$id": _uri("root"), "$ref": "a", "$defs": {"a": resource, "t": t}}


def _rooted(written: dict[str, Any], dialect: str | None = None) -> dict[str, Any]:
    """Two levels of resources two by two, a2 and b2 each naming e by a
    pointer into resource s, e writing *written*; r a resource of two
    properties, s's root."""
    schema = _holding({"properties": {"p": {"$ref": _uri("s") + "#/$defs/e"}}})
    schema["$defs"]["s"] = {
        "$id": _uri("s"),
        "properties": {"q": {"type": "string"}, "t": {"type": "string"}},
        "$defs": {"e": written},
    }
    schema["$defs"]["r"] = {
        "$id": _uri("r"),
        "properties": {"q": {"type": "string"}, "t": {"type": "string"}},
    }
    if dialect is not None:
        schema["$schema"] = dialect
    # As a listing parses it: a2 and b2 each holding their own p.
    return json.loads(json.dumps(schema))


def _landing_on_the_root(written: dict[str, Any]) -> dict[str, Any]:
    """As :func:`_rooted` in 2019-09, the root and s declaring
    ``$recursiveAnchor: true``: a ``$recursiveRef`` in e lands on the
    root."""
    schema = _rooted(written, _D2019)
    schema["$recursiveAnchor"] = True
    schema["$defs"]["s"]["$recursiveAnchor"] = True
    return schema


def _dynamic_landing_on_the_root(written: dict[str, Any]) -> dict[str, Any]:
    """As :func:`_rooted` in 2020-12, the root and r declaring
    ``$dynamicAnchor: n``: a ``$dynamicRef`` in e naming r's n lands on the
    root."""
    schema = _rooted(written, _D2020)
    schema["$dynamicAnchor"] = "n"
    schema["$defs"]["r"]["$dynamicAnchor"] = "n"
    return schema


def _recursive(named: str, keyword: str = "$recursiveRef") -> dict[str, Any]:
    """A resource r whose root writes *keyword* ``"#"``, the root naming r
    as *named* says."""
    resource = {"$id": "r", keyword: "#", "properties": {"q": {"type": "string"}}}
    return {
        "$schema": _D2020 if keyword == "$dynamicRef" else _D2019,
        "$id": _uri("root"),
        "$defs": {"r": resource},
        "properties": {"p": {"$ref": named}},
    }


# Each schema, and what compiling its subschemas more than once costs, as
# jsonschema-rs does: each compile beyond a subschema's first, and what its
# gathering counts. Without dynamic anchors, the count is jsonschema-rs'
# own number of compiles less one for each subschema it compiles.
_COMPILES = {
    # a2 and b2, each compiled from a1 and from b1.
    "a-diamond-of-resources": (_resources(2), 2),
    "a-chain-of-resources": (
        {
            "$id": _uri("root"),
            "$ref": "a",
            "$defs": {
                "a": {"$id": _uri("a"), "$ref": "b"},
                "b": {"$id": _uri("b"), "$ref": "c"},
                "c": {"$id": _uri("c")},
            },
        },
        0,
    ),
    # Customers, their orders, and the orders' products: each scope reaching
    # a resource again closes a cycle on it, none compiles it twice.
    "three-resources-reaching-one-another": (
        _related(
            ("customer", "order"),
            ("order", "customer"),
            ("order", "product"),
            ("product", "order"),
        ),
        0,
    ),
    # Each compiled once for each path without a repeat from the first.
    "four-resources-each-reaching-the-others": (
        _related(*((of, to) for of in "wxyz" for to in "wxyz" if of != to)),
        48,
    ),
    # Named by its $id, then by a pointer from the root: two targets, t and
    # both its properties compiled twice.
    "one-target-named-two-ways": (
        {
            "$id": _uri("root"),
            "$defs": {"t": {"$id": _uri("t"), "properties": {"a": {}, "b": {}}}},
            "properties": {"named": {"$ref": "t"}, "pointed": {"$ref": "#/$defs/t"}},
        },
        3,
    ),
    # The gatherings' 25, then a2 and b2 compiled twice, each weighing 1,
    # its boolean subschema's 1 and its gathering's 1: 25 + 2 x 3.
    "a-gathering-resource-in-two-scopes": (_resources(2, gathering=True), 31),
    # a2 and b2 compiled twice, each weighing 1 and its 20 booleans.
    "booleans-compiled-again-weigh-one-each": (
        _holding({"properties": {f"p{at}": True for at in range(20)}}),
        42,
    ),
    # Each weighing 1, and 1 for each 8 of its 11 values: the string's 1,
    # and 1 for each 128 of its characters.
    "a-string-weighs-by-its-length": (_holding({"const": "x" * 1280}), 4),
    # Each weighing 1, its boolean's 1, and 1 for each 8 of its 11 values:
    # the properties' object, and 1 for each 128 characters of the name.
    "a-member-name-weighs-by-its-length": (_holding({"properties": {"x" * 1280: True}}), 6),
    # Each weighing 1, and 1 for each 8 of its 41 values, the array included: 6.
    "values-compiled-again-weigh-one-per-eight": (
        _holding({"required": [f"p{at}" for at in range(40)]}),
        12,
    ),
    # e, applied in place by the root, then referenced by it: e and up twice.
    "a-resource-applied-in-place": (
        {
            "$id": _uri("root"),
            "allOf": [{"$id": "e", "properties": {"up": {"$ref": "root"}}}],
            "properties": {"x": {"$ref": "e"}},
        },
        2,
    ),
    # A $ref lands where it names, o, however the reading first reaches m:
    # jsonschema-rs compiles 17 beyond the first, o's diamond in each scope,
    # and the anchor names bound and searched add 8.
    **{
        f"a-ref-to-a-dynamic-anchor-reached-{first}-first": (_anchored(first), 25)
        for first in ("m", "x")
    },
    # jsonschema-rs compiles 5 beyond the first. Each of the four landings
    # outside h compares h's three names with the scope's: 12; the scopes'
    # names bound and the resources searched add 19.
    "the-names-a-landing-compares-count": (_compared(3, 2), 36),
    # The 2020-12 meta-schema, compiled in each resource's scope: each
    # compile, the first too, weighs the 123 objects it and its vocabularies
    # hold.
    **{f"the-meta-schema-in-{count}-scopes": (_meta(count), 123 * count) for count in (1, 3)},
    # A $recursiveRef naming the resource it is written at: another target
    # than the pointer naming r, so r and q compile twice; none where the
    # root named r by its $id.
    "a-recursive-ref-to-its-resource-named-by-a-pointer": (_recursive("#/$defs/r"), 2),
    "a-recursive-ref-to-its-resource-named-by-its-id": (_recursive("r"), 0),
    # An empty reference names its resource's root as "#" does, and counts
    # as it: s, reached from e in each of a2's and b2's scopes.
    **{
        f"an-{name}-ref-to-a-root-reached-by-a-pointer": (_rooted({"$ref": written}), 16)
        for name, written in (("empty", ""), ("anchored", "#"))
    },
    # A $recursiveRef naming another subschema compiles what it names too, as
    # a $ref to it: r beside s, from e in each of a2's and b2's scopes.
    "a-recursive-ref-naming-another-resource": (
        _rooted({"$recursiveRef": _uri("r")}, _D2019),
        25,
    ),
    # Whether it names another document is read from what it names, not from
    # a $ref beside it: s, e's own resource, adds no scope.
    "a-recursive-ref-naming-its-resource-beside-a-ref-elsewhere": (
        _rooted({"$ref": _uri("r"), "$recursiveRef": _uri("s")}, _D2019),
        25,
    ),
    # The engine compiles no empty $ref: an empty $recursiveRef compiles only
    # where it lands, the root, from e in each scope.
    "an-empty-recursive-ref-landing-on-the-root": (
        _landing_on_the_root({"$recursiveRef": ""}),
        35,
    ),
    # What it names resolves in that document: c's n, not that of b, the
    # resource writing the reference.
    "a-dynamic-ref-naming-another-document-s-anchor": (
        {
            "$id": _uri("root"),
            "$defs": {
                "b": {
                    "$id": _uri("b"),
                    "$defs": {
                        "na": {"$dynamicAnchor": "n"},
                        "g": {"allOf": [{"$dynamicRef": _uri("c") + "#n"}]},
                    },
                },
                "c": {
                    "$id": _uri("c"),
                    "$defs": {"na": {"$dynamicAnchor": "n"}},
                },
            },
            "properties": {"p": {"$ref": _uri("b") + "#/$defs/g"}},
        },
        3,
    ),
    # A $dynamicRef naming a document compiles what it names too, as a $ref
    # with the same value: r, though the reference lands on the root, from e
    # in each scope.
    "a-dynamic-ref-naming-a-document-landing-on-the-root": (
        _dynamic_landing_on_the_root({"$dynamicRef": _uri("r") + "#n"}),
        48,
    ),
    # Where it lands on what it names, that one compile is all.
    "a-dynamic-ref-naming-a-document": (_rooted({"$dynamicRef": _uri("r")}, _D2020), 16),
    # A meta-schema a dynamic reference names, which the engine's registry
    # retrieves for the $ref it is given, is compiled in each scope, as one a
    # $ref names.
    "a-recursive-ref-naming-a-meta-schema": (
        _rooted({"$recursiveRef": _D2019}, _D2019),
        472,
    ),
    "a-dynamic-ref-naming-a-meta-schema": (
        _rooted({"$dynamicRef": _D2020}, _D2020),
        499,
    ),
    # Any other reference naming the subschema writing it compiles nothing.
    **{
        f"a-{keyword.strip('$')}-to-the-subschema-writing-it": (
            _recursive("#/$defs/r", keyword),
            0,
        )
        for keyword in ("$ref", "$dynamicRef")
    },
    # b binds m: a, reached again from b while it compiles, compiles again,
    # then b from a; then a closes the cycle. a, n, b, k and back again: 5,
    # and the name each of the three scopes binding m binds: 3.
    "a-target-reached-again-binding-a-new-name-compiles-again": (
        {
            "$id": _uri("root"),
            "$ref": "a",
            "$defs": {
                "a": {"$id": "a", "properties": {"n": {"$ref": "b"}}},
                "b": {
                    "$id": "b",
                    "$dynamicAnchor": "m",
                    "properties": {"k": {"type": "string"}, "back": {"$ref": "a"}},
                },
            },
        },
        8,
    ),
    # x, from a then from b: x, its if, then and else again.
    "then-and-else-compile-with-their-if": (
        _twice({"$id": "x", "if": {"type": "object"}, "then": {"required": ["k"]}, "else": {}}),
        4,
    ),
    # Draft 7: x, the subschema holding the $ref, t and q again; k, beside
    # the $ref, never compiled.
    "a-draft-7-ref-compiles-without-its-siblings": (
        _twice(
            {"$id": "x", "allOf": [{"$ref": "t", "properties": {"k": {"type": "string"}}}]},
            {"t": {"$id": "t", "properties": {"q": {"type": "string"}}}},
            dialect=_D7,
        ),
        4,
    ),
    # y names x by the root's document and a pointer, a target of its own,
    # in a scope a heads. e, which x applies, starts a resource: a, heading
    # the scope already, is not added again, so t, which e references, is
    # compiled in that scope already. x and e again: 2.
    "a-resource-heading-the-scope-is-not-added-again": (
        _named_through_the_root({"allOf": [{"$id": "e", "$ref": "t"}]}),
        2,
    ),
    # y names x by the root's document: a joins the scope, though x is in
    # a, and t compiles in another scope. x, t and q again: 3.
    "a-ref-naming-another-document-adds-its-resource": (
        _named_through_the_root({"$ref": "t"}),
        3,
    ),
    # x declares $recursiveAnchor below its resource's root, which counts
    # for nothing: q's $recursiveRef lands on a, compiling. Nothing again;
    # the resource searched adds 1.
    "a-recursive-anchor-below-a-resource-root-is-none": (
        {
            "$schema": _D2019,
            "$id": _uri("root"),
            "allOf": [{"$ref": "#/$defs/x"}],
            "properties": {"p": {"$ref": "a"}},
            "$defs": {
                "x": {"$recursiveAnchor": True, "properties": {"k": {"type": "string"}}},
                "a": {
                    "$id": "a",
                    "$recursiveAnchor": True,
                    "properties": {"q": {"$recursiveRef": "#"}},
                },
            },
        },
        1,
    ),
    # b's $dynamicRef lands on the outermost declarer of n in the scope, dc
    # in c, not da in a; the root compiled both by a pointer first. dc and
    # k again: 2; the resources searched and the names bound add 6; what it
    # names, da, compiles again too, as a $ref to a#n would: 5.
    "a-dynamic-ref-lands-on-the-outermost-declarer": (
        {
            "$id": _uri("root"),
            "allOf": [{"$ref": "c#/$defs/dc"}, {"$ref": "a#/$defs/da"}],
            "properties": {"p": {"$ref": "c"}},
            "$defs": {
                "c": {
                    "$id": "c",
                    "properties": {"q": {"$ref": "a"}},
                    "$defs": {"dc": {"$dynamicAnchor": "n", "properties": {"k": {}}}},
                },
                "a": {
                    "$id": "a",
                    "properties": {"r": {"$ref": "b"}},
                    "$defs": {
                        "da": {"$dynamicAnchor": "n", "properties": {"k": {}, "l": {}, "m": {}}}
                    },
                },
                "b": {"$id": "b", "properties": {"s": {"$dynamicRef": "a#n"}}},
            },
        },
        13,
    ),
    # The specification's: the gathering's 4, the anchor name the root's
    # scope binds, and the one tree's landing on the root compares.
    # jsonschema-rs compiles nothing twice.
    "the-strict-tree": (
        {
            "$id": _uri("strict-tree"),
            "$dynamicAnchor": "node",
            "$ref": "tree",
            "unevaluatedProperties": False,
            "$defs": {
                "tree": {
                    "$id": _uri("tree"),
                    "$dynamicAnchor": "node",
                    "type": "object",
                    "properties": {
                        "data": True,
                        "children": {"type": "array", "items": {"$dynamicRef": "#node"}},
                    },
                }
            },
        },
        6,
    ),
}


@pytest.mark.parametrize(("schema", "count"), _COMPILES.values(), ids=_COMPILES)
def test_a_reading_counts_each_compile_beyond_a_subschemas_first(
    schema: dict[str, Any], count: int
) -> None:
    assert _counted(schema) == count


def _beside(schema: dict[str, Any], pointer: tuple[str, ...], value: Any) -> dict[str, Any]:
    """*schema* with *value* written at *pointer*."""
    held = schema
    for key in pointer[:-1]:
        held = held[key]
    held[pointer[-1]] = value
    return schema


# The root, 98 references and 98 resources: 10,000 + 10 x 197, past which 98
# compiles of the meta-schema, 12,054, fail the call; a dynamic reference
# naming it compiles it as a $ref does, even beside data naming the Draft 3
# meta-schema, which roomkit-rs's engine never compiles. A document not held
# a dynamic reference names is no reference that cannot be read: one more
# subschema read.
_META_PAST_THE_BOUND = {
    "referenced": (_meta(98), 11970),
    "dynamically-referenced": (_meta(98, "$dynamicRef"), 11970),
    "beside-draft-3-data": (
        _beside(_meta(98, "$dynamicRef"), ("default",), {"$dynamicRef": _D3}),
        11970,
    ),
    "beside-a-document-not-held": (
        _beside(_meta(98), ("properties", "q"), {"$dynamicRef": "https://x.invalid/a"}),
        11980,
    ),
}


@pytest.mark.parametrize(
    ("schema", "bound"), _META_PAST_THE_BOUND.values(), ids=_META_PAST_THE_BOUND
)
def test_a_meta_schema_is_none_of_the_subschemas_read(schema: dict[str, Any], bound: int) -> None:
    assert _too_costly(schema) == (
        f"it is too costly to check (more than {bound} subschema applications)"
    )


_D6 = "http://json-schema.org/draft-06/schema#"


@pytest.mark.parametrize(
    ("named", "weight"),
    [
        (_D2020, 123),
        (_D2019, 114),
        (_D7, 71),
        (_D7 + "/definitions/nonNegativeInteger", 71),
        (_D6, 68),
        (_D4, 68),
        ("https://json-schema.org/draft/2020-12/meta/applicator", 123),
    ],
)
def test_a_reference_into_a_meta_schema_weighs_its_dialect_s_table(
    named: str, weight: int
) -> None:
    # Whatever the pointer or the vocabulary it names: the objects the
    # dialect's meta-schema reaches, the same count in every implementation.
    assert _counted({"properties": {"p": {"$ref": named}}}) == weight


# A long name copied into the location of each subschema below it, at
# each compile: the property weighs (1 + 1) x 10,252 characters, each of
# its four entries (1 + 1) x 10,260, one per 1,024: 20 + 4 x 20.
_LOCATED = {"properties": {"x" * 10240: {"anyOf": [{"type": "string"} for _ in range(4)]}}}

# Its pointer escaped, "~" and "/" two characters each, and its index
# written in full: the property weighs (1 + 1) x 1,015 / 1,024, entry 10
# (1 + 0) x 1,024 / 1,024, entries 0 to 9 (1 + 0) x 1,023 / 1,024.
_ESCAPED = {"properties": {"~/" * 10 + "x" * 963: {"anyOf": [{} for _ in range(11)]}}}


@pytest.mark.parametrize(
    ("schema", "weight"), [(_LOCATED, 100), (_ESCAPED, 2)], ids=["long", "escaped"]
)
def test_a_compile_weighs_the_locations_the_engine_builds(
    schema: dict[str, Any], weight: int
) -> None:
    assert _counted(schema) == weight


def test_a_long_name_above_many_subschemas_fails_the_call() -> None:
    # 180 KB, compiled once: about 800 MB of locations in jsonschema-rs.
    entries = [{"type": "string"} for _ in range(4000)]
    schema = {"properties": {"x" * 100_000: {"anyOf": entries}}}
    assert read_schema("count", schema).invalid == (
        "it is too costly to check (more than 50020 subschema applications)"
    )


# Each schema whose references two engines would resolve apart, and why it
# is invalid: an identifier written where the dialect writes no subschema,
# in a subschema a reference reaches or one it applies; one anchor
# declared twice in one resource.
_APART = {
    "an-identifier-under-an-unknown-keyword": (
        {
            "x-lib": {"a": {"$id": _uri("a"), "allOf": [{"$ref": "#/$defs/g"}]}},
            "$defs": {"g": {"allOf": [{"$ref": "#/$defs/g"}]}},
            "properties": {"p": {"$ref": "#/x-lib/a", "unevaluatedProperties": False}},
        },
        "a reference reaches an identifier outside the subschemas ('#/x-lib/a')",
    ),
    "an-identifier-named-from-the-document": (
        {
            "$id": _uri("root"),
            "x-lib": {"a": {"$id": "a"}},
            "properties": {"p": {"$ref": _uri("root") + "#/x-lib/a"}},
        },
        "a reference reaches an identifier outside the subschemas "
        "('https://schemas.invalid/root#/x-lib/a')",
    ),
    "a-draft-4-id-under-defs": (
        {
            "$schema": _D4,
            "$defs": {"a": {"id": _uri("a"), "type": "string"}},
            "properties": {"p": {"$ref": "#/$defs/a"}},
        },
        "a reference reaches an identifier outside the subschemas ('#/$defs/a')",
    ),
    "an-identifier-applied-in-place-under-an-unknown-keyword": (
        {
            "$defs": {"q": {"type": "string"}},
            "x-lib": {"a": {"allOf": [{"$id": _uri("y"), "properties": {"p": {"$ref": "z"}}}]}},
            "$ref": "#/x-lib/a",
        },
        "a reference reaches an identifier outside the subschemas ('#/x-lib/a')",
    ),
    # The engines that crawl Draft 4's $defs, if, then and else, or 2019-09's
    # dependencies, hold the identifier there; the others do not.
    "a-draft-4-id-applied-in-place-under-defs": (
        {
            "$schema": _D4,
            "id": _uri("root"),
            "definitions": {"z": {"id": _uri("z"), "type": "string"}},
            "$defs": {
                "a": {
                    "allOf": [
                        {"id": "https://other.invalid/y", "properties": {"p": {"$ref": "z"}}}
                    ]
                }
            },
            "allOf": [{"$ref": "#/$defs/a"}],
        },
        "a reference reaches an identifier outside the subschemas ('#/$defs/a')",
    ),
    "a-draft-4-id-under-if": (
        {
            "$schema": _D4,
            "if": {"id": "https://other.invalid/y", "properties": {"p": {"$ref": "z"}}},
            "allOf": [{"$ref": "#/if"}],
        },
        "a reference reaches an identifier outside the subschemas ('#/if')",
    ),
    "a-2019-09-id-applied-in-place-under-dependencies": (
        {
            "$schema": _D2019,
            "$id": _uri("root"),
            "$defs": {"z": {"$id": _uri("z"), "type": "string"}},
            "dependencies": {"a": {"allOf": [{"$id": "https://other.invalid/y", "$ref": "z"}]}},
            "allOf": [{"$ref": "#/dependencies/a"}],
        },
        "a reference reaches an identifier outside the subschemas ('#/dependencies/a')",
    ),
    # A 2019-09 $recursiveRef reaches its resource's root too, which the
    # engines apply in its place.
    "an-identifier-reached-through-a-recursive-reference-s-root": (
        {
            "$schema": _D2019,
            "$defs": {
                "r": {
                    "$id": _uri("r"),
                    "properties": {"q": {"$ref": "#/x-k"}},
                    "x-k": {"$id": _uri("k")},
                    "$defs": {"x": {"type": "object"}, "s": {"$recursiveRef": "#/$defs/x"}},
                }
            },
            "properties": {"p": {"$ref": _uri("r") + "#/$defs/s"}},
        },
        "a reference reaches an identifier outside the subschemas ('#/x-k')",
    ),
    # A dynamic reference lands on a resource of its dynamic scope declaring
    # its anchor, which the engines apply (RMK-2601).
    **{
        f"an-identifier-reached-where-a-{keyword}-reference-lands": (
            {
                "$schema": dialect,
                "$defs": {
                    "r": {
                        "$id": _uri("r"),
                        **anchor,
                        "properties": {"q": {"$ref": "#/x-k"}},
                        "x-k": {"$id": _uri("k")},
                        "$defs": {"m": {"$ref": _uri("r2") + "#/$defs/s"}},
                    },
                    "r2": {"$id": _uri("r2"), **anchor, "$defs": {"s": landing, "x": {}}},
                },
                "properties": {"p": {"$ref": _uri("r") + "#/$defs/m"}},
            },
            "a reference reaches an identifier outside the subschemas ('#/x-k')",
        )
        for keyword, dialect, anchor, landing in (
            ("recursive", _D2019, {"$recursiveAnchor": True}, {"$recursiveRef": "#/$defs/x"}),
            ("dynamic", _D2020, {"$dynamicAnchor": "n"}, {"$dynamicRef": "#n"}),
        )
    },
    "an-anchor-twice": (
        {
            "$id": _uri("root"),
            "$defs": {
                "a": {"$anchor": "x", "allOf": [{"$ref": "#/$defs/a"}]},
                "b": {"$anchor": "x"},
            },
            "properties": {"p": {"$ref": "#x", "unevaluatedProperties": False}},
        },
        "an anchor is declared twice in one resource ('x')",
    ),
    "an-anchor-and-a-dynamic-anchor": (
        {"$defs": {"a": {"$anchor": "x"}, "b": {"$dynamicAnchor": "x"}}},
        "an anchor is declared twice in one resource ('x')",
    ),
    "a-draft-7-fragment-id-twice": (
        {"$schema": _D7, "definitions": {"a": {"$id": "#x"}, "b": {"$id": "#x"}}},
        "an anchor is declared twice in one resource ('x')",
    ),
    "a-draft-4-fragment-id-twice": (
        {"$schema": _D4, "definitions": {"a": {"id": "#x"}, "b": {"id": "#x"}}},
        "an anchor is declared twice in one resource ('x')",
    ),
}


@pytest.mark.parametrize(("schema", "invalid"), _APART.values(), ids=_APART)
def test_a_schema_two_engines_would_resolve_apart_is_invalid(
    schema: dict[str, Any], invalid: str
) -> None:
    assert read_schema("count", schema).invalid == invalid


_ALIKE = {
    "an-identifier-where-the-dialect-writes-subschemas": {
        "$defs": {"a": {"$id": _uri("a"), "type": "string"}},
        "properties": {"p": {"$ref": "#/$defs/a"}},
    },
    # Below an identifier outside the subschemas, one without: resolved
    # where the reference is written, as both engines do.
    "an-identifier-in-data-on-the-way": {
        "$defs": {"d": {"const": {"$id": _uri("c"), "k": {"type": "string"}}}},
        "properties": {"p": {"$ref": "#/$defs/d/const/k"}},
    },
    "no-identifier-under-an-unknown-keyword": {
        "x-lib": {"a": {"type": "string"}},
        "properties": {"p": {"$ref": "#/x-lib/a"}},
    },
    "an-identifier-outside-no-reference-reaches": {"x-lib": {"a": {"$id": _uri("a")}}},
    "one-name-in-two-resources": {
        "$defs": {
            "a": {"$id": _uri("a"), "$anchor": "x"},
            "b": {"$id": _uri("b"), "$anchor": "x"},
        }
    },
    "an-anchor-and-a-dynamic-anchor-on-one-subschema": {
        "$defs": {"a": {"$anchor": "x", "$dynamicAnchor": "x"}}
    },
}


@pytest.mark.parametrize("schema", _ALIKE.values(), ids=_ALIKE)
def test_a_schema_both_engines_resolve_alike_is_read(schema: dict[str, Any]) -> None:
    assert read_schema("count", schema).invalid is None


@pytest.mark.parametrize(
    ("schema", "invalid"),
    [
        (
            {"$defs": {"a": {"$schema": _D4, "id": 5}}},
            "a reference cannot be read (AttributeError)",
        ),
        # Beside a $ref, which draft 7 reads alone: only its cost is read.
        (
            {"$schema": _D7, "$ref": "#/x", "x": {"$ref": "#/y", "not": {"$id": 5}}, "y": {}},
            "a reference cannot be read (AttributeError)",
        ),
        # A name no reference can name declares nothing; the root's
        # meta-schema does not read a subschema of another dialect.
        (
            {
                "$schema": _D7,
                "definitions": {
                    "a": {"$schema": _D2019, "$defs": {"p": {"$anchor": 5}, "q": {"$anchor": 5}}}
                },
            },
            None,
        ),
    ],
    ids=["an-identifier", "an-identifier-beside-a-ref", "an-anchor"],
)
def test_an_identifier_or_an_anchor_that_is_no_string_is_read(
    schema: dict[str, Any], invalid: str | None
) -> None:
    assert read_schema("count", schema).invalid == invalid


def test_resources_compiled_once_per_scope_fail_the_call_past_the_bound() -> None:
    # 12 levels: jsonschema-rs compiles 16 382 times, no subschema gathering.
    with pytest.raises(RuntimeError) as raised:
        check_structured_content("count", _resources(12), SimpleNamespace(structured_content={}))
    assert str(raised.value).startswith(
        "Invalid schema for tool count: it is too costly to check (more than "
    )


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
            "$defs": {"t": {"$id": "t", "$dynamicAnchor": "n"}},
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


def _read_pair(past: bool, aspect: str | None = None) -> dict[str, Any]:
    """A gatherer under a property no result holds, read in 94 subschemas:
    the root, the gatherer, its 57 references to ``many``, ``many``, its 27
    references to ``one``, ``one``, and the gatherer's ``if``, ``then``,
    ``else``, two ``dependentSchemas`` and ``not``.

    It counts itself, 57 x (1 + 1 + 27 x (1 + 1 + 5)) through ``many``, 47
    for its ``true``, then ``if``, ``then``, ``else`` and both dependent
    schemas: 10 940, the bound; ``not`` and ``contentSchema`` count nothing.
    *past* writes one ``true`` more: 10 941.

    An *aspect* of the rule (:data:`_ASPECTS`) is written beside, with as
    many more ``true`` as keep the count on the bound.
    """
    entries, defs, root, read, count = _ASPECTS[aspect] if aspect else ([], {}, {}, 0, 0)
    trues = 47 + PER * read - count + past
    gatherer = {
        "allOf": [{"$ref": "#/$defs/many"} for _ in range(57)] + entries + [True] * trues,
        "if": {},
        "then": {},
        "else": {},
        "dependentSchemas": {"a": {}, "b": {}},
        "not": {},
        "contentSchema": {},
        "unevaluatedProperties": False,
    }
    return {
        **root,
        "$defs": {
            "many": {"allOf": [{"$ref": "#/$defs/one"} for _ in range(27)]},
            "one": {"anyOf": [True] * 5},
            **defs,
        },
        "properties": {"p": gatherer},
    }


# Each aspect of the rule: what it writes in the gatherer's allOf, in $defs
# and at the root, then the subschemas it adds to those read, and what it
# adds to the count.
_ASPECTS: dict[str, tuple[list[Any], dict[str, Any], dict[str, Any], int, int]] = {
    # The reference, o its target and t, where it may land: 1 + max(1, 1 + 50);
    # then the walk's 1, the resource searched resolving the reference.
    "a-dynamic-ref-its-costliest-landing": (
        [{"$dynamicRef": "https://schemas.invalid/o#n"}],
        {
            "o": {"$id": "https://schemas.invalid/o", "$dynamicAnchor": "n"},
            "t": {
                "$id": "https://schemas.invalid/t",
                "$dynamicAnchor": "n",
                "anyOf": [True] * 50,
            },
        },
        {},
        3,
        53,
    ),
    # Read as draft-07, nothing would gather: a $schema below the root, in
    # a keyword no dialect knows, has the whole schema read with every one.
    "a-dialect-below-the-root": (
        [],
        {},
        {"$schema": _D7, "x-dialect": {"$schema": _D2020}},
        0,
        0,
    ),
    # The same, $schema only a member of enum's data.
    "a-dialect-in-data": (
        [],
        {"data": {"enum": [{"$schema": "data"}]}},
        {"$schema": _D7},
        0,
        0,
    ),
    # The same, $schema only the name of a property.
    "a-property-named-schema": (
        [],
        {"named": {"properties": {"$schema": {"type": "string"}}}},
        {"$schema": _D7},
        0,
        0,
    ),
    # The subschema alone: its then and else, without an if, unread.
    "then-and-else-without-an-if": (
        [{"then": {"anyOf": [True] * 50}, "else": {"anyOf": [True] * 50}}],
        {},
        {},
        1,
        1,
    ),
    # The reference and o, its target: t, under a keyword no dialect knows,
    # is no declarer, as referencing does not look there: 1 + 1, not 52; then
    # the walk's 1, as above.
    "a-declarer-under-an-unknown-keyword": (
        [{"$dynamicRef": "https://schemas.invalid/o#n"}],
        {"o": {"$id": "https://schemas.invalid/o", "$dynamicAnchor": "n"}},
        {
            "x-hidden": {
                "t": {
                    "$id": "https://schemas.invalid/t",
                    "$dynamicAnchor": "n",
                    "anyOf": [True] * 50,
                }
            }
        },
        2,
        3,
    ),
}


@pytest.mark.parametrize("aspect", [None, *_ASPECTS], ids=["the-pair", *_ASPECTS])
@pytest.mark.parametrize("past", [False, True], ids=["at-its-bound", "past-its-bound"])
def test_a_reading_at_its_bound_passes_and_one_past_it_fails_the_call(
    past: bool, aspect: str | None
) -> None:
    schema = _read_pair(past, aspect)
    bound = BASE + PER * (94 + (_ASPECTS[aspect][3] if aspect else 0))
    assert _counted(schema) == bound + past
    refused = f"it is too costly to check (more than {bound} subschema applications)"
    if aspect is not None:
        # The reading alone: checking ~900 subschemas against the 2020-12
        # meta-schema, as a call does first, takes jsonschema 0.1 s.
        assert _too_costly(schema) == (refused if past else None)
        return
    checked = SimpleNamespace(structured_content={})
    if not past:
        check_structured_content("count", schema, checked)
        return
    with pytest.raises(RuntimeError) as raised:
        check_structured_content("count", schema, checked)
    assert str(raised.value) == f"Invalid schema for tool count: {refused}"


def _levels(number: int, through: Callable[[Any], dict[str, Any]]) -> dict[str, Any]:
    """*number* levels above a record, each gathering, reaching the one below
    *through* a keyword."""
    defs = {"l0": {"properties": {"id": {"type": "integer"}}}}
    for level in range(1, number + 1):
        below = {"$ref": f"#/$defs/l{level - 1}"}
        defs[f"l{level}"] = {**through(below), "unevaluatedProperties": False}
    return {"$defs": defs, "$ref": f"#/$defs/l{number}"}


_G = {"unevaluatedProperties": False}
"""Applies itself, and gathers itself: 2."""
_TWO = {"allOf": [_G, True], "unevaluatedProperties": False}
"""Applies itself, 2 and 1, gathers the three and applies 2 again: 9."""

# Each schema, and the most one of its gatherings applies again at one value:
# each subschema of allOf, anyOf, oneOf and if it goes through that gathers,
# or reaches one that does, whole, then what it applies again looking into
# every subschema it reaches in place.
_AGAIN = {
    "no-gathering": ({"allOf": [{}, {}]}, 0),
    "nothing-gathering-in-its-turn": (
        {
            "$defs": {"base": {"allOf": [{}, {"allOf": [{}]}]}},
            "oneOf": [{"allOf": [{"$ref": "#/$defs/base"}]}, {"$ref": "#/$defs/base"}],
            "if": {"anyOf": [{}]},
            "unevaluatedProperties": False,
        },
        0,
    ),
    "each-subschema-of-all-of-any-of-and-one-of": (
        {"allOf": [_G, {}, True], "anyOf": [_G], "oneOf": [_G], "unevaluatedProperties": False},
        6,
    ),
    "an-if-not-its-then-nor-else": (
        {"if": _G, "then": _G, "else": _G, "unevaluatedProperties": False},
        2,
    ),
    "not-a-dependent-schema": (
        {"dependentSchemas": {"a": _G, "b": _G}, "unevaluatedProperties": False},
        0,
    ),
    "not-a-reference-s-target-but-what-looking-into-it-applies": (
        {"$defs": {"x": {"allOf": [_G]}}, "$ref": "#/$defs/x", "unevaluatedProperties": False},
        2,
    ),
    # The inner allOf's subschema applies itself and 2: 3, then those 2.
    "what-a-subschema-applies-whole-then-again-inside-it": (
        {"allOf": [{"allOf": [_G]}], "unevaluatedItems": False},
        3 + 2,
    ),
    "a-gathering-applied-whole-then-looked-into": (
        {"allOf": [_TWO], "unevaluatedProperties": False},
        9 + 2,
    ),
    # An object or an array: one of the two keywords gathers at a value.
    "both-keywords-once": (
        {"allOf": [{**_TWO, "unevaluatedItems": False}], "unevaluatedProperties": False},
        9 + 2,
    ),
    "two-gatherings-at-two-values-apart": ({"properties": {"a": _TWO, "b": {**_TWO}}}, 2),
    # #n resolves to o, or lands on t: 1 + 7 applied, then 6 again inside it.
    "a-dynamic-ref-its-costliest-landing": (
        {
            "$defs": {
                "o": {"$id": "https://schemas.invalid/o", "$dynamicAnchor": "n"},
                "t": {
                    "$id": "https://schemas.invalid/t",
                    "$dynamicAnchor": "n",
                    "allOf": [_G, _G, _G],
                },
            },
            "allOf": [{"$dynamicRef": "https://schemas.invalid/o#n"}],
            "unevaluatedProperties": False,
        },
        8 + 6,
    ),
    # t gathers, o applies more: 1 + 4.
    "a-dynamic-ref-one-of-whose-landings-gathers": (
        {
            "$defs": {
                "o": {
                    "$id": "https://schemas.invalid/o",
                    "$dynamicAnchor": "n",
                    "allOf": [{}, {}, {}],
                },
                "t": {**_G, "$id": "https://schemas.invalid/t", "$dynamicAnchor": "n"},
            },
            "allOf": [{"$dynamicRef": "https://schemas.invalid/o#n"}],
            "unevaluatedProperties": False,
        },
        5,
    ),
}


@pytest.mark.parametrize(("schema", "again"), _AGAIN.values(), ids=_AGAIN)
def test_a_gathering_counts_what_it_applies_again(schema: dict[str, Any], again: int) -> None:
    assert applied_again(_graph(schema), 1 << 62) == again


_THROUGH: dict[str, Callable[[Any], dict[str, Any]]] = {
    "all-of": lambda below: {"allOf": [below]},
    "any-of": lambda below: {"anyOf": [below, {"type": "string"}]},
    "one-of": lambda below: {"oneOf": [below, {"type": "string"}]},
    "if": lambda below: {"if": below},
}


@pytest.mark.parametrize("through", _THROUGH.values(), ids=_THROUGH)
def test_nested_gatherings_fail_every_call_past_what_they_apply_again(
    through: Callable[[Any], dict[str, Any]],
) -> None:
    # Each level multiplies a check by about 2.6 in roomkit-rs: 6 levels are
    # checked, and 7 are refused as they are read, in both.
    checked = SimpleNamespace(structured_content={"id": 1})
    check_structured_content("count", _levels(6, through), checked)
    with pytest.raises(RuntimeError, match=r"^Invalid schema for tool count: it is too costly"):
        check_structured_content("count", _levels(7, through), checked)


def test_what_a_gathering_applies_again_is_read_past_its_bound_at_once() -> None:
    # 2.6^400 applications: each count stops past the bound.
    graph = _graph(_levels(400, _THROUGH["all-of"]))
    assert applied_again(graph, AGAIN) == AGAIN + 1


def test_a_schema_referencing_cannot_crawl_is_read_without_its_crawl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Draft 7 dependencies mixing a schema and an array: referencing's crawl
    # from the root fails there. The reading crawls the schema itself, its
    # identifiers resolved by RFC 3986, so each anchor it misses fails at
    # once, never crawling again.
    schema = {
        "$schema": _D7,
        "$ref": "#/definitions/x",
        "definitions": {"x": {}},
        "properties": {"bad": {"dependencies": {"a": {}, "b": ["c"]}}},
        "allOf": [{"$ref": f"#nope{i}"} for i in range(40)],
    }
    crawls: list[Any] = []
    subresources = referencing.Resource.subresources

    def counted(resource: Any) -> Any:
        if resource.contents is schema:
            crawls.append(resource)
        return subresources(resource)

    monkeypatch.setattr(referencing.Resource, "subresources", counted)
    assert read_schema("count", schema).invalid is None
    assert crawls == []


# Results holding subschemas, so that the meta-schema walks the scope, one
# with a member a subschema declaring the meta-schema's anchor refuses.
_ANY_SUBSCHEMA = [
    {"properties": {"p": {"type": "string"}}},
    {"properties": {"p": {"type": 5}}},
    {"properties": {"p": {}}, "x": 1},
    {"properties": {"p": {"x": 1}}},
    {"items": {"minimum": "a"}},
]

# Under a Draft 7 root with an $id whose dependencies hold a schema before an
# array, which referencing cannot crawl: s, the subschema a result's member
# is checked against, the definitions beside it, and the results.
_UNCRAWLABLE: dict[str, tuple[dict[str, Any], dict[str, Any], list[Any]]] = {
    "a-meta-schema-walking-the-scope": ({"$ref": _D2020}, {}, _ANY_SUBSCHEMA),
    "a-gatherer-looking-up-the-meta-anchor": (
        {"$schema": _D2020, "$dynamicRef": _D2020 + "#meta", "unevaluatedProperties": False},
        {},
        _ANY_SUBSCHEMA,
    ),
    # Its $ref in an allOf: beside a $ref, Draft 7's descent leaves its $id.
    "a-document-declaring-the-meta-anchor": (
        {
            "$schema": _D2020,
            "$id": "https://schemas.invalid/n",
            "$dynamicAnchor": "meta",
            "allOf": [{"$ref": _D2020}],
            "unevaluatedProperties": False,
        },
        {},
        _ANY_SUBSCHEMA,
    ),
    "a-subschema-declaring-the-meta-anchor": (
        {
            "$schema": _D2020,
            "$dynamicAnchor": "meta",
            "$ref": _D2020,
            "unevaluatedProperties": False,
        },
        {},
        _ANY_SUBSCHEMA,
    ),
    "a-document-in-the-scope-the-meta-schema-walks": (
        {"$schema": _D2020, "$id": "https://schemas.invalid/n", "allOf": [{"$ref": _D2020}]},
        {},
        [*_ANY_SUBSCHEMA, 5],
    ),
    "a-ref-to-a-document": (
        {"$ref": "e"},
        {"e": {"$id": "https://schemas.invalid/e", "type": "string"}},
        ["a", 1],
    ),
    "a-ref-to-a-draft-7-anchor": (
        {"$ref": "#f"},
        {"f": {"$id": "#f", "type": "string"}},
        ["a", 1],
    ),
    "a-ref-to-an-anchor": (
        {"$ref": "#f"},
        {"f": {"$schema": _D2020, "$anchor": "f", "type": "string"}},
        ["a", 1],
    ),
    # sub/e, then g within it: https://schemas.invalid/sub/g.
    "a-ref-to-a-document-a-relative-id-names": (
        {"$ref": "sub/g"},
        {"e": {"$id": "sub/e", "definitions": {"g": {"$id": "g", "type": "string"}}}},
        ["a", 1],
    ),
    "a-recursive-ref-through-a-document": (
        {"$ref": "r"},
        {
            "r": {
                "$schema": _D2019,
                "$id": "https://schemas.invalid/r",
                "$recursiveAnchor": True,
                "properties": {"k": {"$recursiveRef": "#"}},
                "unevaluatedProperties": False,
            }
        },
        [{"k": {"k": {}}}, {"k": {"k": {"x": 1}}}],
    ),
}


def _with_dependencies(
    nested: dict[str, Any], definitions: dict[str, Any], dependencies: dict[str, Any]
) -> dict[str, Any]:
    return {
        "$schema": _D7,
        "$id": "https://schemas.invalid/tool",
        "dependencies": dependencies,
        "definitions": definitions,
        "properties": {"s": nested},
    }


def _verdict(schema: dict[str, Any], result: Any) -> str:
    """What a call answering *result* gets under *schema*."""
    try:
        check_structured_content("count", schema, SimpleNamespace(structured_content=result))
    except RuntimeError as error:
        return str(error)
    return "valid"


@pytest.mark.parametrize("case", _UNCRAWLABLE)
def test_a_schema_referencing_cannot_crawl_reads_and_checks_as_the_one_it_can(case: str) -> None:
    # Its twin writes the array first, which referencing crawls: the
    # documents the schema embeds, and the anchors it declares, are found
    # all the same, each result has the same verdict, the reading the same
    # count.
    nested, definitions, results = _UNCRAWLABLE[case]
    schema = _with_dependencies(nested, definitions, {"c": {"properties": {}}, "a": ["b"]})
    twin = _with_dependencies(nested, definitions, {"a": ["b"], "c": {"properties": {}}})
    _, specification = _dialect("count", schema)
    base = "https://schemas.invalid/tool"
    with pytest.raises(AttributeError):
        referencing.Registry().with_resource(base, specification.create_resource(schema)).crawl()
    assert _counted(schema) == _counted(twin)
    verdicts = [_verdict(twin, {"s": result}) for result in results]
    assert not any(verdict.startswith("Invalid schema") for verdict in verdicts)
    assert [_verdict(schema, {"s": result}) for result in results] == verdicts


# Subschemas referencing's crawl fails on for another reason: a value no
# schema where their dialect writes one.
_NOT_CRAWLED = {
    "draft-4-items-true": ({"$schema": _D4, "items": True}, [5, [1]]),
    "a-number-in-defs": ({"$schema": _D2020, "$defs": {"x": 5}, "type": "string"}, ["a", 5]),
}


@pytest.mark.parametrize("case", _NOT_CRAWLED)
def test_a_subschema_referencing_cannot_crawl_is_checked_as_jsonschema_does(case: str) -> None:
    # Each result has jsonschema's verdict; where jsonschema raises, the call
    # fails as an invalid schema naming its exception.
    nested, results = _NOT_CRAWLED[case]
    schema = {"$schema": _D7, "$id": "https://schemas.invalid/tool", "properties": {"s": nested}}
    for result in results:
        assert _verdict(schema, {"s": result}) == _plain_verdict(schema, {"s": result})


def _plain_verdict(schema: dict[str, Any], result: Any) -> str:
    """:func:`_verdict` as jsonschema alone gives it."""
    validator = jsonschema.validators.validator_for(schema)(schema)
    try:
        error = jsonschema.exceptions.best_match(validator.iter_errors(result))
    except (KeyError, AttributeError, TypeError) as failure:
        return f"Invalid schema for tool count: {type(failure).__name__}"
    if error is None:
        return "valid"
    return f"Invalid structured content returned by tool count: {error}"


def test_a_document_a_schema_dependency_embeds_is_found_beside_an_array() -> None:
    # Read whatever the kind of the dependencies beside it, as referencing
    # reads it when the array is written as the schema it stands for.
    dependency = {"$id": "https://schemas.invalid/d", "type": "string"}
    schema = _with_dependencies({"$ref": "d"}, {}, {"c": dependency, "a": ["b"]})
    twin = _with_dependencies({"$ref": "d"}, {}, {"c": dependency, "a": {"required": ["b"]}})
    verdicts = [_verdict(twin, {"s": result}) for result in ("a", 1)]
    assert verdicts[0] == "valid"
    assert verdicts[1].startswith("Invalid structured content")
    assert [_verdict(schema, {"s": result}) for result in ("a", 1)] == verdicts


def _too_costly(schema: dict[str, Any]) -> str | None:
    """Why reading *schema* finds it too costly to check, if it does."""
    _, specification = _dialect("count", schema)
    reading = _check_references(schema, specification).resolver
    return too_costly_to_read(specification, reading, schema)


def _counted(schema: dict[str, Any]) -> int | None:
    """What reading *schema* counts, unbounded."""
    return count(_graph(schema), 1 << 62)


def _graph(schema: dict[str, Any]) -> Graph:
    _, specification = _dialect("count", schema)
    reading = _check_references(schema, specification).resolver
    return read_graph(specification, reading, schema)
