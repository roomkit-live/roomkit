"""What reading an output schema counts (RFC §21.2, RMK-2336).

roomkit-rs reads by the same rule: each row pins one rule's count, and the
pair lands on the bound exactly. What a check of a result may spend is in
``tests/tools/test_mcp_check_budget.py``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from roomkit.tools._mcp_output_schema import _check_references, _dialect, read_schema
from roomkit.tools._mcp_result import check_structured_content
from roomkit.tools._mcp_schema_cost import BASE, PER, count, too_costly_to_read
from roomkit.tools._mcp_schema_graph import read_graph

jsonschema = pytest.importorskip("jsonschema")
referencing = pytest.importorskip("referencing")

_D4 = "http://json-schema.org/draft-04/schema#"
_D7 = "http://json-schema.org/draft-07/schema#"
_D2019 = "https://json-schema.org/draft/2019-09/schema"
_D2020 = "https://json-schema.org/draft/2020-12/schema"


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
    "a-document-held-one": ({"$ref": _D2020, "unevaluatedProperties": False}, 2),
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
    # The gatherings' 25, then a2 and b2 compiled twice, each weighing 1
    # and its gathering's 1: 25 + 2 x 2.
    "a-gathering-resource-in-two-scopes": (_resources(2, gathering=True), 29),
    # e, applied in place by the root, then referenced by it: e and up twice.
    "a-resource-applied-in-place": (
        {
            "$id": _uri("root"),
            "allOf": [{"$id": "e", "properties": {"up": {"$ref": "root"}}}],
            "properties": {"x": {"$ref": "e"}},
        },
        2,
    ),
    # The specification's: the gathering's 4, then the anchor name the root's
    # scope binds. jsonschema-rs compiles nothing twice.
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
        5,
    ),
}


@pytest.mark.parametrize(("schema", "count"), _COMPILES.values(), ids=_COMPILES)
def test_a_reading_counts_each_compile_beyond_a_subschemas_first(
    schema: dict[str, Any], count: int
) -> None:
    assert _counted(schema) == count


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


def test_a_schema_referencing_cannot_crawl_is_read_in_one_crawl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Draft 7 dependencies mixing a schema and an array: referencing's crawl
    # from the root fails there. Each anchor the reading misses fails at
    # once, the crawl not tried again.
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
    assert len(crawls) == 1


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
    _, reading = _check_references(schema, specification)
    return too_costly_to_read(specification, reading, schema)


def _counted(schema: dict[str, Any]) -> int | None:
    """What reading *schema* counts, unbounded."""
    _, specification = _dialect("count", schema)
    _, reading = _check_references(schema, specification)
    return count(read_graph(specification, reading, schema), 1 << 62)
