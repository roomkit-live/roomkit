"""What an MCP tool's output schema applies, as its check is counted (RFC §21.2).

The subschemas the root applies, in the dialect the schema is read in, those
the references reach and those a dynamic reference may land on, each a node
with what it applies: in place, to the members of an object, or to the items
of an array. :mod:`~roomkit.tools._mcp_schema_cost` counts a check on it.
``referencing`` comes with the ``mcp`` extra: imported where it is used.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

LEAF = -1
"""A target that applies nothing further: a boolean subschema, a document not
held."""

HELD = -2
"""A target in a meta-schema the host holds."""


class _Applies(Enum):
    """How a keyword applies its subschemas, and to what."""

    EACH = auto()  # each subschema of an array, in place
    ONE = auto()  # its subschema, in place
    BRANCH = auto()  # then, else: the costlier, beside an if
    DEPENDENT = auto()  # a member's subschema, to an object holding the member
    NAMED = auto()  # properties: each to the member it names
    EVERY_MEMBER = auto()  # patternProperties
    OTHER_MEMBERS = auto()  # additionalProperties
    NAMES = auto()  # propertyNames: to each member's name
    GATHERED_MEMBERS = auto()  # unevaluatedProperties
    ITEMS_EITHER = auto()  # items before 2020-12: one subschema, or one per index
    ITEMS_AFTER = auto()  # 2020-12 items, after prefixItems
    AT_INDEX = auto()  # prefixItems
    MORE_ITEMS = auto()  # additionalItems, after an items array
    EVERY_ITEM = auto()  # contains
    GATHERED_ITEMS = auto()  # unevaluatedItems
    UNAPPLIED_ONE = auto()  # contentSchema: written, never applied
    UNAPPLIED_MANY = auto()  # $defs, definitions: written, never applied


_DRAFT_4 = {
    "allOf": _Applies.EACH,
    "anyOf": _Applies.EACH,
    "oneOf": _Applies.EACH,
    "not": _Applies.ONE,
    "properties": _Applies.NAMED,
    "patternProperties": _Applies.EVERY_MEMBER,
    "additionalProperties": _Applies.OTHER_MEMBERS,
    "items": _Applies.ITEMS_EITHER,
    "additionalItems": _Applies.MORE_ITEMS,
    "dependencies": _Applies.DEPENDENT,
    "definitions": _Applies.UNAPPLIED_MANY,
}
_DRAFT_6 = {**_DRAFT_4, "propertyNames": _Applies.NAMES, "contains": _Applies.EVERY_ITEM}
_DRAFT_7 = {**_DRAFT_6, "if": _Applies.ONE, "then": _Applies.BRANCH, "else": _Applies.BRANCH}
_DRAFT_2019 = {
    **{keyword: applies for keyword, applies in _DRAFT_7.items() if keyword != "dependencies"},
    "dependentSchemas": _Applies.DEPENDENT,
    "unevaluatedProperties": _Applies.GATHERED_MEMBERS,
    "unevaluatedItems": _Applies.GATHERED_ITEMS,
    "contentSchema": _Applies.UNAPPLIED_ONE,
    "$defs": _Applies.UNAPPLIED_MANY,
}
_DRAFT_2020 = {
    **{
        keyword: applies
        for keyword, applies in _DRAFT_2019.items()
        if keyword != "additionalItems"
    },
    "items": _Applies.ITEMS_AFTER,
    "prefixItems": _Applies.AT_INDEX,
}
_KEYWORDS = {
    "draft-04": _DRAFT_4,
    "draft-06": _DRAFT_6,
    "draft-07": _DRAFT_7,
    "draft2019-09": _DRAFT_2019,
    "draft2020-12": _DRAFT_2020,
}
"""Where each dialect applies subschemas, by its ``referencing`` name."""

_REFERENCES = {
    "draft-04": ("$ref",),
    "draft-06": ("$ref",),
    "draft-07": ("$ref",),
    "draft2019-09": ("$ref", "$recursiveRef"),
    "draft2020-12": ("$ref", "$dynamicRef"),
}
_REF_ALONE = frozenset({"draft-04", "draft-06", "draft-07"})
"""Where a ``$ref`` makes its siblings unread."""

_ARRAYS = frozenset({_Applies.EACH, _Applies.AT_INDEX, _Applies.ITEMS_EITHER})
_MAPS = frozenset(
    {_Applies.DEPENDENT, _Applies.NAMED, _Applies.EVERY_MEMBER, _Applies.UNAPPLIED_MANY}
)


@dataclass(frozen=True, slots=True)
class Group:
    """Targets a subschema applies in place to the value it is applied to:
    each counts, or only the costliest; through a reference or not."""

    targets: tuple[int, ...]
    costliest: bool = False
    reference: bool = False


@dataclass(slots=True)
class Node:
    """A subschema, and what it applies."""

    groups: list[Group] = field(default_factory=list)
    dependent: list[tuple[str, int]] = field(default_factory=list)
    named: list[tuple[str, int]] = field(default_factory=list)
    every_member: list[int] = field(default_factory=list)
    other_members: list[tuple[frozenset[str], int]] = field(default_factory=list)
    names: list[int] = field(default_factory=list)
    at_index: list[tuple[int, int]] = field(default_factory=list)
    from_index: list[tuple[int, int]] = field(default_factory=list)
    # What a gathering pass applies again: additionalProperties and
    # unevaluatedProperties to every member, contains and unevaluatedItems to
    # every item.
    regathered_members: list[int] = field(default_factory=list)
    regathered_items: list[int] = field(default_factory=list)
    gathers_members: bool = False
    gathers_items: bool = False

    def in_place(self) -> Iterator[int]:
        """The nodes it applies in place."""
        for group in self.groups:
            yield from (target for target in group.targets if target >= 0)
        yield from (target for _, target in self.dependent if target >= 0)


def read_nodes(specification: Any, resolver: Any, schema: dict[str, Any]) -> list[Node]:
    """The nodes *schema* applies, read in *specification* from *resolver*,
    the root's; the root first."""
    return _Reading(specification, resolver, schema).nodes()


class _Reading:
    """The subschemas a schema's root applies, and what each applies in turn."""

    def __init__(self, specification: Any, resolver: Any, schema: dict[str, Any]) -> None:
        self._specification = specification
        self._keywords = _KEYWORDS[specification.name]
        self._held = _containers(schema)
        self._nodes: list[Node] = []
        self._index: dict[int, int] = {}
        self._pending: list[tuple[int, dict[str, Any], Any]] = []
        self._dynamic: dict[str, list[tuple[Any, Any]]] = {}
        self._recursive: list[tuple[Any, Any]] = []
        self._find_anchors(resolver, schema)
        self._target(schema, resolver)

    def nodes(self) -> list[Node]:
        while self._pending:
            node, contents, resolver = self._pending.pop()
            self._fill(self._nodes[node], contents, resolver)
        return self._nodes

    def _target(self, contents: Any, resolver: Any) -> int:
        """The node of *contents*, reached at *resolver*."""
        if not isinstance(contents, dict):
            return LEAF
        if id(contents) not in self._held:
            return HELD
        node = self._index.get(id(contents))
        if node is None:
            node = self._index[id(contents)] = len(self._nodes)
            self._nodes.append(Node())
            self._pending.append((node, contents, resolver))
        return node

    def _child(self, contents: Any, resolver: Any) -> int | None:
        """The node of a subschema written at *resolver*, or ``None`` for
        what is no subschema."""
        if isinstance(contents, bool):
            return LEAF
        if not isinstance(contents, dict):
            return None
        resource = self._specification.create_resource(contents)
        return self._target(contents, resolver.in_subresource(resource))

    def _fill(self, node: Node, contents: dict[str, Any], resolver: Any) -> None:
        for keyword in _REFERENCES[self._specification.name]:
            reference = contents.get(keyword)
            if isinstance(reference, str):
                node.groups.append(self._reference(keyword, reference, resolver))
        if self._specification.name in _REF_ALONE and "$ref" in contents:
            # Its siblings are not read in these dialects.
            return
        for keyword, value in contents.items():
            applies = self._keywords.get(keyword)
            if applies is not None:
                self._apply(node, applies, value, contents, resolver)
        if "if" in contents and "then" in self._keywords:
            branches = [
                self._child(contents[key], resolver) for key in ("then", "else") if key in contents
            ]
            kept = tuple(target for target in branches if target is not None)
            if kept:
                node.groups.append(Group(kept, costliest=True))

    def _apply(
        self, node: Node, applies: _Applies, value: Any, contents: dict[str, Any], resolver: Any
    ) -> None:
        """Records on *node* what the keyword holding *value* applies."""
        if applies in _MAPS:
            if isinstance(value, dict) and applies is not _Applies.UNAPPLIED_MANY:
                for name, subschema in value.items():
                    target = self._child(subschema, resolver)
                    if target is not None:
                        _apply_named(node, applies, name, target)
            return
        if applies in _ARRAYS and (
            applies is not _Applies.ITEMS_EITHER or isinstance(value, list)
        ):
            for index, subschema in enumerate(value if isinstance(value, list) else ()):
                target = self._child(subschema, resolver)
                if target is None:
                    continue
                if applies is _Applies.EACH:
                    node.groups.append(Group((target,)))
                else:
                    node.at_index.append((index, target))
            return
        target = self._child(value, resolver)
        if target is not None:
            _apply_one(node, applies, target, contents)

    def _reference(self, keyword: str, reference: str, resolver: Any) -> Group:
        """Where a reference lands: its target, and where a dynamic one may
        land instead."""
        if keyword == "$recursiveRef":
            landings = [self._reached(resolver, "#")]
            landings += [self._target(*declared) for declared in self._recursive]
        else:
            landings = [self._reached(resolver, reference)]
            anchor = reference.partition("#")[2]
            if anchor and not anchor.startswith("/"):
                landings += [self._target(*declared) for declared in self._dynamic.get(anchor, ())]
        return Group(tuple(landings), costliest=len(landings) > 1, reference=True)

    def _reached(self, resolver: Any, reference: str) -> int:
        """The node *reference* resolves to, or a leaf: a document not held,
        or a reference outside where the reading resolves them."""
        from referencing.exceptions import Unresolvable

        try:
            resolved = resolver.lookup(reference)
        except (Unresolvable, ValueError, TypeError, KeyError, AttributeError):
            return LEAF
        return self._target(resolved.contents, resolved.resolver)

    def _find_anchors(self, resolver: Any, schema: dict[str, Any]) -> None:
        """Where a dynamic reference may land: every subschema the schema
        writes declaring a ``$dynamicAnchor`` (2020-12), or
        ``$recursiveAnchor: true`` (2019-09), with its resolver."""
        dynamic = self._specification.name == "draft2020-12"
        if not dynamic and self._specification.name != "draft2019-09":
            return
        pending: list[tuple[dict[str, Any], Any]] = [(schema, resolver)]
        while pending:
            contents, at = pending.pop()
            anchor = contents.get("$dynamicAnchor")
            if dynamic and isinstance(anchor, str):
                self._dynamic.setdefault(anchor, []).append((contents, at))
            if not dynamic and contents.get("$recursiveAnchor") is True:
                self._recursive.append((contents, at))
            for written in _written(self._keywords, contents):
                resource = self._specification.create_resource(written)
                pending.append((written, at.in_subresource(resource)))


def _apply_named(node: Node, applies: _Applies, name: str, target: int) -> None:
    if applies is _Applies.DEPENDENT:
        node.dependent.append((name, target))
    elif applies is _Applies.NAMED:
        node.named.append((name, target))
    else:
        node.every_member.append(target)


def _apply_one(node: Node, applies: _Applies, target: int, contents: dict[str, Any]) -> None:
    """Records on *node* the subschema *target* of a keyword holding one."""
    if applies is _Applies.ONE:
        node.groups.append(Group((target,)))
    elif applies is _Applies.OTHER_MEMBERS:
        named = contents.get("properties")
        node.other_members.append((frozenset(named if isinstance(named, dict) else ()), target))
        node.regathered_members.append(target)
    elif applies is _Applies.NAMES:
        node.names.append(target)
    elif applies is _Applies.GATHERED_MEMBERS:
        node.every_member.append(target)
        node.regathered_members.append(target)
        node.gathers_members = True
    elif applies is _Applies.ITEMS_AFTER:
        prefix = contents.get("prefixItems")
        node.from_index.append((len(prefix) if isinstance(prefix, list) else 0, target))
    elif applies is _Applies.MORE_ITEMS:
        items = contents.get("items")
        if isinstance(items, list):
            node.from_index.append((len(items), target))
    elif applies is _Applies.ITEMS_EITHER:
        node.from_index.append((0, target))
    elif applies is _Applies.EVERY_ITEM or applies is _Applies.GATHERED_ITEMS:
        node.from_index.append((0, target))
        node.regathered_items.append(target)
        node.gathers_items = node.gathers_items or applies is _Applies.GATHERED_ITEMS
    # then and else count beside their if; a contentSchema is never applied.


def _written(keywords: dict[str, _Applies], contents: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """The subschemas *contents* writes, applied or not, ``dependencies`` read
    in every dialect."""
    for keyword, value in contents.items():
        applies = keywords.get(keyword)
        if keyword == "dependencies" or applies in _MAPS:
            many = value.values() if isinstance(value, dict) else ()
        elif applies in _ARRAYS:
            many = value if isinstance(value, list) else (value,)
        elif applies is not None:
            many = (value,)
        else:
            continue
        yield from (each for each in many if isinstance(each, dict))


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
    """The strongly connected components of what *nodes* apply in place:
    each node's component, and each component's nodes, a component after
    every component it reaches (Tarjan's algorithm, without recursion)."""
    order = [-1] * len(nodes)
    low = [0] * len(nodes)
    on_stack = [False] * len(nodes)
    component = [-1] * len(nodes)
    members: list[list[int]] = []
    stack: list[int] = []
    counter = 0
    for start in range(len(nodes)):
        if order[start] != -1:
            continue
        frames: list[tuple[int, list[int], int]] = []
        visit = start
        while True:
            if visit != -1:
                order[visit] = low[visit] = counter
                counter += 1
                stack.append(visit)
                on_stack[visit] = True
                frames.append((visit, list(nodes[visit].in_place()), 0))
                visit = -1
            if not frames:
                break
            node, successors, at = frames[-1]
            if at < len(successors):
                frames[-1] = (node, successors, at + 1)
                successor = successors[at]
                if order[successor] == -1:
                    visit = successor
                elif on_stack[successor]:
                    low[node] = min(low[node], order[successor])
                continue
            frames.pop()
            if frames:
                parent = frames[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == order[node]:
                closed: list[int] = []
                while True:
                    member = stack.pop()
                    on_stack[member] = False
                    component[member] = len(members)
                    closed.append(member)
                    if member == node:
                        break
                members.append(closed)
    return component, members
