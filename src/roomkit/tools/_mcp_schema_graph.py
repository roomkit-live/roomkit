"""What an MCP tool's output schema reaches in place, as its reading is
counted (RFC §21.2).

The subschemas the root applies, in the dialect the schema is read in, those
the references reach and those a dynamic reference may land on, each a node
with the targets it reaches in place: where a gathering of what was
evaluated goes, in both engines. :mod:`~roomkit.tools._mcp_schema_cost`
counts a reading on them. ``referencing`` comes with the ``mcp`` extra:
imported where it is used.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

LEAF = -1
"""A target that reaches nothing further: a boolean subschema, a document
other than the schema, a reference that resolves nowhere."""


class _Shape(Enum):
    """Where a keyword holds its subschemas."""

    ONE = auto()  # its value
    EACH = auto()  # each entry of its array
    NAMED = auto()  # each object or boolean of its object
    EITHER = auto()  # items before 2020-12: one subschema, or an array of them


_DRAFT_4 = {
    "allOf": _Shape.EACH,
    "anyOf": _Shape.EACH,
    "oneOf": _Shape.EACH,
    "not": _Shape.ONE,
    "properties": _Shape.NAMED,
    "patternProperties": _Shape.NAMED,
    "additionalProperties": _Shape.ONE,
    "items": _Shape.EITHER,
    "additionalItems": _Shape.ONE,
    "dependencies": _Shape.NAMED,
}
_DRAFT_6 = {**_DRAFT_4, "propertyNames": _Shape.ONE, "contains": _Shape.ONE}
_DRAFT_7 = {**_DRAFT_6, "if": _Shape.ONE, "then": _Shape.ONE, "else": _Shape.ONE}
_DRAFT_2019 = {
    **{keyword: shape for keyword, shape in _DRAFT_7.items() if keyword != "dependencies"},
    "dependentSchemas": _Shape.NAMED,
    "unevaluatedProperties": _Shape.ONE,
    "unevaluatedItems": _Shape.ONE,
}
_DRAFT_2020 = {
    **{keyword: shape for keyword, shape in _DRAFT_2019.items() if keyword != "additionalItems"},
    "items": _Shape.ONE,
    "prefixItems": _Shape.EACH,
}
_EVERY_DIALECT = {**_DRAFT_2020, **_DRAFT_4, **_DRAFT_2019}
"""Every dialect's keywords at once, ``items`` as either."""

_APPLIED = {
    "draft-04": _DRAFT_4,
    "draft-06": _DRAFT_6,
    "draft-07": _DRAFT_7,
    "draft2019-09": _DRAFT_2019,
    "draft2020-12": _DRAFT_2020,
}
"""Where each dialect applies subschemas, by its ``referencing`` name."""

_WRITTEN = {
    **_EVERY_DIALECT,
    "$defs": _Shape.NAMED,
    "definitions": _Shape.NAMED,
    "contentSchema": _Shape.ONE,
}
"""Where a schema writes subschemas, applied or not, in any dialect."""

_REFERENCES = {
    "draft-04": ("$ref",),
    "draft-06": ("$ref",),
    "draft-07": ("$ref",),
    "draft2019-09": ("$ref", "$recursiveRef"),
    "draft2020-12": ("$ref", "$dynamicRef"),
}
_EVERY_REFERENCE = ("$ref", "$recursiveRef", "$dynamicRef")

_IN_PLACE = frozenset(
    {"allOf", "anyOf", "oneOf", "if", "then", "else", "dependentSchemas", "dependencies"}
)
"""Where a subschema is reached in place, as a gathering follows it. ``not``
applies its subschema in place too, but no gathering looks into it."""

_GATHERING = ("unevaluatedProperties", "unevaluatedItems")


@dataclass(slots=True)
class Node:
    """A subschema read, or the subschemas a dynamic reference may land on:
    the groups of targets it reaches in place, each counting its costliest."""

    groups: list[tuple[int, ...]] = field(default_factory=list)
    gathers: int = 0
    """How many of ``unevaluatedProperties`` and ``unevaluatedItems`` it writes."""
    landings: bool = False
    """Whether it stands for where a dynamic reference may land, no subschema."""

    def in_place(self) -> Iterator[int]:
        """The nodes it reaches in place."""
        for group in self.groups:
            yield from (target for target in group if target != LEAF)


def read_nodes(specification: Any, resolver: Any, schema: dict[str, Any]) -> list[Node]:
    """The nodes *schema* reaches, read in *specification* from *resolver*,
    the root's; the root first."""
    return _Reading(specification, resolver, schema).nodes()


class _Reading:
    """The subschemas a schema's root applies, and what each reaches in place.

    A schema with a subschema below its root that writes its own ``$schema``
    is read with every dialect's keywords: ``jsonschema`` switches dialect
    there, and so does what that subschema references, so no gathering hides
    in a dialect the reading did not take.
    """

    def __init__(self, specification: Any, resolver: Any, schema: dict[str, Any]) -> None:
        self._specification = specification
        self._held = _containers(schema)
        self._nodes: list[Node] = []
        self._index: dict[int, int] = {}
        self._pending: list[tuple[int, dict[str, Any], Any]] = []
        self._dynamic: dict[str, list[tuple[Any, Any]]] = {}
        self._recursive: list[tuple[Any, Any]] = []
        self._landings: dict[str | None, int] = {}
        if self._find_anchors(resolver, schema):
            self._applied, self._references = _EVERY_DIALECT, _EVERY_REFERENCE
        else:
            self._applied = _APPLIED[specification.name]
            self._references = _REFERENCES[specification.name]
        self._target(schema, resolver)

    def nodes(self) -> list[Node]:
        while self._pending:
            node, contents, resolver = self._pending.pop()
            self._fill(self._nodes[node], contents, resolver)
        return self._nodes

    def _target(self, contents: Any, resolver: Any) -> int:
        """The node of *contents*, reached at *resolver*."""
        if not isinstance(contents, dict) or id(contents) not in self._held:
            return LEAF
        node = self._index.get(id(contents))
        if node is None:
            node = self._index[id(contents)] = len(self._nodes)
            self._nodes.append(Node())
            self._pending.append((node, contents, resolver))
        return node

    def _child(self, contents: Any, resolver: Any) -> int:
        """The node of a subschema written at *resolver*."""
        if not isinstance(contents, dict):
            return LEAF
        resource = self._specification.create_resource(contents)
        return self._target(contents, resolver.in_subresource(resource))

    def _fill(self, node: Node, contents: dict[str, Any], resolver: Any) -> None:
        for keyword in self._references:
            reference = contents.get(keyword)
            if isinstance(reference, str):
                node.groups.append(self._reference(keyword, reference, resolver))
        node.gathers = sum(
            keyword in self._applied and keyword in contents for keyword in _GATHERING
        )
        for keyword, value in contents.items():
            shape = self._applied.get(keyword)
            if shape is None or (keyword in ("then", "else") and "if" not in contents):
                # then and else apply only beside an if.
                continue
            for subschema in _held(shape, value):
                target = self._child(subschema, resolver)
                if keyword in _IN_PLACE:
                    node.groups.append((target,))

    def _reference(self, keyword: str, reference: str, resolver: Any) -> tuple[int, ...]:
        """Where a reference lands: its target, or for a dynamic one, the
        costliest of its target and where it may land instead."""
        if keyword == "$recursiveRef":
            return (self._reached(resolver, "#"), self._landing(None))
        target = self._reached(resolver, reference)
        anchor = reference.partition("#")[2]
        if keyword == "$dynamicRef" and anchor and not anchor.startswith("/"):
            return (target, self._landing(anchor))
        return (target,)

    def _landing(self, anchor: str | None) -> int:
        """The node standing for every subschema declaring *anchor* as its
        ``$dynamicAnchor``, or ``$recursiveAnchor: true`` for ``None``: one
        per anchor, whatever the references to it."""
        node = self._landings.get(anchor)
        if node is None:
            declared = self._recursive if anchor is None else self._dynamic.get(anchor, [])
            landings = Node(landings=True)
            node = self._landings[anchor] = len(self._nodes)
            self._nodes.append(landings)
            landings.groups.append(tuple(self._target(*each) for each in declared))
        return node

    def _reached(self, resolver: Any, reference: str) -> int:
        """The node *reference* resolves to, or a leaf: a document not held,
        or a reference outside where the reading resolves them."""
        from referencing.exceptions import Unresolvable

        try:
            resolved = resolver.lookup(reference)
        except (Unresolvable, ValueError, TypeError, KeyError, AttributeError):
            return LEAF
        return self._target(resolved.contents, resolved.resolver)

    def _find_anchors(self, resolver: Any, schema: dict[str, Any]) -> bool:
        """Find where a dynamic reference may land: every subschema the
        schema writes declaring a ``$dynamicAnchor``, or
        ``$recursiveAnchor: true``, with its resolver. Whether one below
        the root writes its own ``$schema``."""
        nested = False
        pending: list[tuple[dict[str, Any], Any]] = [(schema, resolver)]
        while pending:
            contents, at = pending.pop()
            nested = nested or (contents is not schema and "$schema" in contents)
            anchor = contents.get("$dynamicAnchor")
            if isinstance(anchor, str):
                self._dynamic.setdefault(anchor, []).append((contents, at))
            if contents.get("$recursiveAnchor") is True:
                self._recursive.append((contents, at))
            for keyword, value in contents.items():
                shape = _WRITTEN.get(keyword)
                for written in _held(shape, value) if shape is not None else ():
                    if isinstance(written, dict):
                        resource = self._specification.create_resource(written)
                        pending.append((written, at.in_subresource(resource)))
        return nested


def _held(shape: _Shape, value: Any) -> Iterator[Any]:
    """What a keyword of *shape* holds in *value* as subschemas: an object or
    a boolean, ``dependencies``' arrays left out."""
    if shape is _Shape.ONE or (shape is _Shape.EITHER and not isinstance(value, list)):
        many: Any = (value,)
    elif shape is _Shape.NAMED:
        many = value.values() if isinstance(value, dict) else ()
    else:
        many = value if isinstance(value, list) else ()
    yield from (each for each in many if isinstance(each, dict | bool))


def _containers(schema: Any) -> set[int]:
    """The ids of every object and array *schema* holds, itself included."""
    held: set[int] = set()
    pending = [schema]
    while pending:
        each = pending.pop()
        if isinstance(each, dict):
            held.add(id(each))
            pending.extend(each.values())
        elif isinstance(each, list):
            held.add(id(each))
            pending.extend(each)
    return held


def components(nodes: list[Node]) -> tuple[list[int], list[list[int]]]:
    """The strongly connected components of what *nodes* reach in place:
    each node's component, and each component's nodes, a component after
    every component it reaches (Tarjan's algorithm, without recursion)."""
    search = _Tarjan(nodes)
    for start in range(len(nodes)):
        if search.order[start] == -1:
            search.visit(start)
    return search.component, search.members


class _Tarjan:
    """Tarjan's search, each node's frame on a stack of its own."""

    def __init__(self, nodes: list[Node]) -> None:
        self._nodes = nodes
        self.order = [-1] * len(nodes)
        self._low = [0] * len(nodes)
        self._on_stack = [False] * len(nodes)
        self._stack: list[int] = []
        self._entered = 0
        self.component = [-1] * len(nodes)
        self.members: list[list[int]] = []

    def visit(self, start: int) -> None:
        frames = [self._enter(start)]
        while frames:
            node, successors = frames[-1]
            successor = next(successors, None)
            if successor is None:
                frames.pop()
                if frames:
                    parent = frames[-1][0]
                    self._low[parent] = min(self._low[parent], self._low[node])
                self._close(node)
            elif self.order[successor] == -1:
                frames.append(self._enter(successor))
            elif self._on_stack[successor]:
                self._low[node] = min(self._low[node], self.order[successor])

    def _enter(self, node: int) -> tuple[int, Iterator[int]]:
        self.order[node] = self._low[node] = self._entered
        self._entered += 1
        self._stack.append(node)
        self._on_stack[node] = True
        return node, self._nodes[node].in_place()

    def _close(self, node: int) -> None:
        """Close *node*'s component, if *node* is its root."""
        if self._low[node] != self.order[node]:
            return
        closed: list[int] = []
        while True:
            member = self._stack.pop()
            self._on_stack[member] = False
            self.component[member] = len(self.members)
            closed.append(member)
            if member == node:
                break
        self.members.append(closed)
