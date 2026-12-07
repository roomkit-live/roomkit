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
from functools import cache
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

_IN_PLACE = frozenset({"allOf", "anyOf", "oneOf", "if", "then", "else", "dependentSchemas"})
"""Where a subschema is reached in place, as a gathering follows it. ``not``
and ``dependencies`` apply theirs in place too, but no gathering looks into
them, in either engine: ``dependencies`` is no keyword where a gathering is."""

_TESTED = frozenset({"allOf", "anyOf", "oneOf", "if"})
"""Where a gathering applies a subschema to the value again, whole, before it
looks into it: what one the value breaks evaluated does not count."""

_GATHERING = ("unevaluatedProperties", "unevaluatedItems")

_REF_ALONE = frozenset({"draft-04", "draft-06", "draft-07"})
"""The dialects where a ``$ref``'s siblings apply nothing."""


RECURSIVE = ""
"""The anchor name a ``$recursiveRef`` resolves by: ``$recursiveAnchor: true``."""

PER_VALUE = 8
"""How many values written outside its subschemas weigh as much as compiling
a subschema: jsonschema-rs compiles eight names of a ``required``, or values
of an ``enum``, in about the time it compiles a subschema; a boolean
subschema, in about that time too."""

PER_CHARACTERS = 128
"""How many characters of a string, or of a member's name, weigh as much as
one more value: jsonschema-rs copies them at each compile, about 1 KB in the
time of a subschema's compile."""

_PER_LOCATED = PER_VALUE * PER_CHARACTERS
"""How many characters of a subschema's locations weigh as much as compiling it."""

_META_WEIGHTS = (
    ("https://json-schema.org/draft/2020-12/", 123),
    ("https://json-schema.org/draft/2019-09/", 114),
    ("http://json-schema.org/draft-07/", 71),
    ("http://json-schema.org/draft-06/", 68),
    ("http://json-schema.org/draft-04/", 68),
)
"""What each compile of a subschema of a dialect's meta-schemas weighs,
whatever the subschema: the objects the dialect's meta-schema reaches, its
vocabularies included, each once, as jsonschema-rs holds them."""


@dataclass(frozen=True, slots=True)
class Reference:
    """A reference as jsonschema-rs compiles it: the subschema it names, how,
    and whether it resolves in the dynamic scope."""

    target: int
    pointer: str | None
    """Its fragment when a JSON pointer: a target named another way is
    another target to jsonschema-rs, compiled apart."""
    other_document: bool
    """Whether it names a document other than the resource it is written in."""
    anchor: str | None
    """The dynamic anchor it resolves by, :data:`RECURSIVE` for
    ``$recursiveRef``; ``None`` for a reference resolved where it is written."""


@dataclass(slots=True)
class Node:
    """A subschema read, or the subschemas a dynamic reference may land on:
    the groups of targets it reaches in place, each counting its costliest."""

    groups: list[tuple[int, ...]] = field(default_factory=list)
    tested: list[int] = field(default_factory=list)
    """Those of its targets a gathering applies again before it looks into
    them (:data:`_TESTED`)."""
    gathers: int = 0
    """How many of ``unevaluatedProperties`` and ``unevaluatedItems`` it writes."""
    weight: int = 1
    """What compiling it weighs, what it applies aside: one, one for each
    boolean subschema it holds, and one for each :data:`PER_VALUE` other
    values it writes outside its subschemas, a string, and a member's name,
    counting one more for each :data:`PER_CHARACTERS` characters; and
    :attr:`located`."""
    located: int = 0
    """What building its locations weighs, at each compile, the first too:
    jsonschema-rs writes its JSON pointer for it and for each keyword it
    writes. One for each :data:`PER_VALUE` x :data:`PER_CHARACTERS`
    characters of its pointer from its document's root, once for it and
    once for each member it writes."""
    landings: bool = False
    """Whether it stands for where a dynamic reference may land, no subschema."""
    held: bool = False
    """Whether it is a subschema of a document other than the schema, one
    jsonschema-rs holds (a dialect's meta-schemas): no subschema read, it
    weighs its dialect's :data:`_META_WEIGHTS`, at each compile, the first
    too."""
    resource: int = -1
    """The resource it is written in: the root, or a subschema whose ``$id``
    starts one."""
    steps: list[int | Reference] = field(default_factory=list)
    """What jsonschema-rs compiles with it, in the order it does: each
    subschema it applies, and each reference it writes."""

    def in_place(self) -> Iterator[int]:
        """The nodes it reaches in place."""
        for group in self.groups:
            yield from (target for target in group if target != LEAF)


@dataclass(slots=True)
class Graph:
    """The nodes a schema's reading reaches, the root first, and where its
    dynamic references may land."""

    nodes: list[Node]
    anchors: dict[int, frozenset[str]]
    """The dynamic anchors each resource declares, by name;
    :data:`RECURSIVE` for ``$recursiveAnchor: true`` at its root."""
    declarers: dict[tuple[int, str], int]
    """The node declaring each resource's dynamic anchor of a name."""


def read_graph(specification: Any, resolver: Any, schema: dict[str, Any]) -> Graph:
    """The nodes *schema* reaches, read in *specification* from *resolver*,
    the root's."""
    return _Reading(specification, resolver, schema).graph()


class _Reading:
    """The subschemas a schema's root applies, and what each reaches in place.

    A schema holding any object below its root with a member named
    ``$schema``, data included, is read whole with every dialect's keywords:
    ``jsonschema`` switches dialect at a subschema writing its own, and so
    does what that subschema references, so no gathering hides in a dialect
    the reading did not take.
    """

    def __init__(self, specification: Any, resolver: Any, schema: dict[str, Any]) -> None:
        import attrs
        from referencing.exceptions import Unresolvable
        from rpds import List

        self._evolve = attrs.evolve
        self._unscoped = List()
        self._specification = specification
        self._misses = (Unresolvable, ValueError, TypeError, KeyError, AttributeError)
        self._pointers, nested = _containers(schema)
        self._nodes: list[Node] = []
        self._index: dict[int, int] = {}
        self._pending: list[tuple[int, dict[str, Any], Any]] = []
        self._dynamic: dict[str, list[tuple[Any, Any]]] = {}
        self._recursive: list[tuple[Any, Any]] = []
        self._landings: dict[str | None, int] = {}
        self._elsewhere: dict[int, int] = {}
        self._resources: dict[int, int] = {}
        self._resolvers: dict[int, tuple[Any, int]] = {}
        self._unknown = -1
        self._find_anchors(resolver, schema)
        if nested:
            self._applied, self._references = _EVERY_DIALECT, _EVERY_REFERENCE
        else:
            self._applied = _APPLIED[specification.name]
            self._references = _REFERENCES[specification.name]
        self._alone = not nested and specification.name in _REF_ALONE
        self._target(schema, resolver)

    def graph(self) -> Graph:
        while self._pending:
            node, contents, resolver = self._pending.pop()
            self._fill(self._nodes[node], contents, resolver)
        anchors: dict[int, set[str]] = {}
        declarers: dict[tuple[int, str], int] = {}
        declared = [*self._dynamic.items(), (RECURSIVE, self._recursive)]
        for name, held in declared:
            for contents, at in held:
                resource = self._resource(at)
                if name == RECURSIVE and self._resources.get(id(contents)) != resource:
                    # jsonschema-rs looks for $recursiveAnchor at a resource's root only.
                    continue
                anchors.setdefault(resource, set()).add(name)
                node = self._index.get(id(contents))
                if node is not None:
                    declarers.setdefault((resource, name), node)
        frozen = {resource: frozenset(names) for resource, names in anchors.items()}
        return Graph(self._nodes, frozen, declarers)

    def _target(self, contents: Any, resolver: Any) -> int:
        """The node of *contents*, reached at *resolver*."""
        if not isinstance(contents, dict) or id(contents) not in self._pointers:
            return LEAF
        node = self._index.get(id(contents))
        if node is None:
            node = self._index[id(contents)] = len(self._nodes)
            self._nodes.append(Node(resource=self._resource(resolver)))
            self._pending.append((node, contents, resolver))
        return node

    def _resource(self, resolver: Any) -> int:
        """The resource *resolver* resolves in, by the object at its root; a
        resource ``referencing`` cannot name counts apart."""
        # Held with its resolver, so that no other one takes its id.
        known = self._resolvers.get(id(resolver))
        if known is not None:
            return known[1]
        try:
            root = resolver.lookup("").contents
        except self._misses:
            self._unknown -= 1
            resource = self._unknown
        else:
            resource = self._resources.setdefault(id(root), len(self._resources))
        self._resolvers[id(resolver)] = (resolver, resource)
        return resource

    def _child(self, contents: Any, resolver: Any) -> int:
        """The node of a subschema written at *resolver*."""
        if not isinstance(contents, dict):
            return LEAF
        resource = self._specification.create_resource(contents)
        return self._target(contents, resolver.in_subresource(resource))

    def _fill(self, node: Node, contents: dict[str, Any], resolver: Any) -> None:
        node.gathers = sum(
            keyword in self._applied and keyword in contents for keyword in _GATHERING
        )
        node.located = (1 + len(contents)) * self._pointers[id(contents)] // _PER_LOCATED
        node.weight = _weight(contents) + node.located
        # Drafts 4 to 7: jsonschema-rs compiles a $ref without its siblings.
        alone = self._alone and "$ref" in contents
        for keyword, value in contents.items():
            if keyword in self._references:
                if isinstance(value, str):
                    self._fill_reference(node, contents, keyword, value, resolver)
                continue
            shape = self._applied.get(keyword)
            if shape is None or (keyword in ("then", "else") and "if" not in contents):
                # then and else apply only beside an if.
                continue
            for subschema in _held(shape, value):
                target = self._child(subschema, resolver)
                if keyword in _IN_PLACE:
                    node.groups.append((target,))
                if keyword in _TESTED:
                    node.tested.append(target)
                if target != LEAF and not alone and keyword not in ("then", "else"):
                    node.steps.append(target)
            if keyword == "if" and not alone:
                # jsonschema-rs compiles then and else with their if.
                node.steps.extend(self._branches(contents, resolver))

    def _fill_reference(
        self, node: Node, contents: dict[str, Any], keyword: str, value: str, resolver: Any
    ) -> None:
        """Reads the reference *keyword*, written *value* in *contents*, into
        *node*: what it reaches in place, and what roomkit-rs's engine
        compiles of it. That engine is given an empty reference as ``#``,
        and what a ``$recursiveRef`` other than ``#`` or a ``$dynamicRef``
        naming a document names as a ``$ref`` too, which it compiles unless
        empty (roomkit-rs's ``adapted``)."""
        named = "#" if keyword == "$recursiveRef" or not value else value
        resolved = self._lookup(resolver, named)
        target = LEAF
        if resolved is not None:
            target = self._target(resolved.contents, resolved.resolver)
        node.groups.append(self._reference(keyword, value, target))
        if target == LEAF:
            target = self._held_target(resolved)
        step = self._step(keyword, named, contents, resolved, target, resolver)
        if step is not None:
            node.steps.append(step)
        if _names_too(keyword, value):
            self._fill_named(node, contents, value, resolver)

    def _fill_named(self, node: Node, contents: dict[str, Any], value: str, resolver: Any) -> None:
        """Adds to *node* what the ``$ref`` the engine is given for a dynamic
        reference written *value* compiles: a property no result has holds
        it, which no gathering reaches."""
        resolved = self._lookup(resolver, value)
        target = LEAF
        if resolved is not None:
            target = self._target(resolved.contents, resolved.resolver)
        if target == LEAF:
            target = self._held_target(resolved)
        step = self._step("$ref", value, contents, resolved, target, resolver)
        if step is not None:
            node.steps.append(step)

    def _branches(self, contents: dict[str, Any], resolver: Any) -> Iterator[int]:
        for branch in ("then", "else"):
            for subschema in _held(_Shape.ONE, contents.get(branch)):
                target = self._child(subschema, resolver)
                if target != LEAF:
                    yield target

    def _step(
        self,
        keyword: str,
        named: str,
        contents: dict[str, Any],
        resolved: Any,
        target: int,
        resolver: Any,
    ) -> Reference | None:
        """The reference *contents* writes as jsonschema-rs compiles it, or
        ``None`` where it compiles nothing: reaching nothing the schema
        holds, or a ``$ref`` or ``$dynamicRef`` naming the subschema writing
        it (an empty one is named ``#``). A ``$recursiveRef`` naming it is a
        target of its own, compiled again where a JSON pointer named the
        subschema."""
        if not named or target == LEAF:
            return None
        if resolved.contents is contents and keyword != "$recursiveRef":
            return None
        document, _, fragment = named.partition("#")
        pointer = fragment if fragment.startswith("/") else None
        if keyword == "$recursiveRef":
            anchor = RECURSIVE if resolved.contents.get("$recursiveAnchor") is True else None
        elif keyword == "$dynamicRef" and fragment and pointer is None:
            anchor = fragment if resolved.contents.get("$dynamicAnchor") == fragment else None
        else:
            anchor = None
        here = self._resource(resolver)
        other = bool(document) and self._named_resource(resolver, document) != here
        return Reference(target, pointer, other, anchor)

    def _held_target(self, resolved: Any) -> int:
        """The node of a subschema of a document other than the schema, as
        *resolved* reached it there; :data:`LEAF` where it reached none."""
        if resolved is None or not isinstance(resolved.contents, dict):
            return LEAF
        node = self._elsewhere.get(id(resolved.contents))
        if node is None:
            node = self._elsewhere[id(resolved.contents)] = len(self._nodes)
            weight = _held_weights().get(id(resolved.contents), _META_WEIGHTS[0][1])
            resource = self._resource(resolved.resolver)
            self._nodes.append(Node(weight=weight, held=True, resource=resource))
        return node

    def _named_resource(self, resolver: Any, document: str) -> int:
        """The resource a reference's *document* names."""
        try:
            named = resolver.lookup(document)
        except self._misses:
            self._unknown -= 1
            return self._unknown
        return self._resource(named.resolver)

    def _reference(self, keyword: str, reference: str, target: int) -> tuple[int, ...]:
        """Where a reference to *target* lands: its target, or for a dynamic
        one, the costliest of its target and where it may land instead."""
        if keyword == "$recursiveRef":
            return (target, self._landing(None))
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

    def _lookup(self, resolver: Any, reference: str) -> Any:
        """What *reference* resolves to where it is written, or ``None``
        outside where the reading resolves them; a document not held reaches
        no node.

        Resolved in an empty dynamic scope: ``referencing`` resolves a
        ``$dynamicAnchor``'s name in the scope of the lookups that led to
        *resolver*, for a ``$ref`` too, and jsonschema-rs resolves a ``$ref``
        where it is written. A reference into another document is resolved
        in two lookups, the document then the fragment: entering the
        document puts the resource writing the reference in ``referencing``'s
        scope, where a ``$dynamicAnchor`` of the same name would be found
        first. The walk resolves dynamic references in its own scopes
        (:mod:`~roomkit.tools._mcp_schema_walk`)."""
        document, _, fragment = reference.partition("#")
        try:
            resolver = self._evolve(resolver, previous=self._unscoped)
            if document and fragment:
                entered = resolver.lookup(document).resolver
                resolver = self._evolve(entered, previous=self._unscoped)
                reference = f"#{fragment}"
            return resolver.lookup(reference)
        except self._misses:
            return None

    def _find_anchors(self, resolver: Any, schema: dict[str, Any]) -> None:
        """Find where a dynamic reference may land: every subschema the
        schema writes declaring a ``$dynamicAnchor``, or
        ``$recursiveAnchor: true``, with its resolver. Searched where some
        dialect writes subschemas, and under ``$defs``, ``definitions`` and
        ``contentSchema``: not under a keyword no dialect knows, where
        ``referencing`` does not look either."""
        pending: list[tuple[dict[str, Any], Any]] = [(schema, resolver)]
        while pending:
            contents, at = pending.pop()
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


def _names_too(keyword: str, value: str) -> bool:
    """Whether roomkit-rs's engine is given what the reference *keyword*,
    written *value*, names as a ``$ref`` too: a ``$recursiveRef`` other
    than ``#``, a ``$dynamicRef`` naming a document (its value not starting
    with ``#``); none empty."""
    if keyword == "$recursiveRef":
        return value not in ("#", "")
    return keyword == "$dynamicRef" and bool(value) and not value.startswith("#")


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


def _weight(contents: dict[str, Any]) -> int:
    """What compiling *contents* weighs, what it applies aside (:attr:`Node.weight`)."""
    booleans, values = 0, _names(contents)
    for keyword, value in contents.items():
        written_booleans, written = _outside(_WRITTEN.get(keyword), value)
        booleans += written_booleans
        values += written
    return 1 + booleans + values // PER_VALUE


def _outside(shape: _Shape | None, value: Any) -> tuple[int, int]:
    """The boolean subschemas a keyword of *shape* holds in *value*, and the
    other values it writes outside its subschemas: its array or object
    holding them, and whatever is no subschema, each value inside counted."""
    if shape is None:
        return 0, _values(value)
    if shape is _Shape.ONE or (shape is _Shape.EITHER and not isinstance(value, list)):
        held: Any = (value,)
        values = 0
    elif shape is _Shape.NAMED:
        if not isinstance(value, dict):
            return 0, _values(value)
        held, values = value.values(), 1 + _names(value)
    else:
        if not isinstance(value, list):
            return 0, _values(value)
        held, values = value, 1
    booleans = 0
    for each in held:
        if isinstance(each, bool):
            booleans += 1
        elif not isinstance(each, dict):
            values += _values(each)
    return booleans, values


def _values(value: Any) -> int:
    """The JSON values *value* holds, itself included, a string and a
    member's name counting one more for each :data:`PER_CHARACTERS`
    characters."""
    total, pending = 0, [value]
    while pending:
        each = pending.pop()
        total += 1
        if isinstance(each, str):
            total += len(each) // PER_CHARACTERS
        elif isinstance(each, dict):
            total += _names(each)
            pending.extend(each.values())
        elif isinstance(each, list):
            pending.extend(each)
    return total


def _names(members: dict[str, Any]) -> int:
    """What the names of *members* count: one for each
    :data:`PER_CHARACTERS` characters of each."""
    return sum(len(name) // PER_CHARACTERS for name in members)


def _containers(schema: dict[str, Any]) -> tuple[dict[int, int], bool]:
    """The length of the JSON pointer to every object and array *schema*
    holds, itself included, by id, as jsonschema-rs writes it; and whether
    any object below it has a member named ``$schema``."""
    pointers: dict[int, int] = {}
    nested = False
    pending: list[tuple[Any, int]] = [(schema, 0)]
    while pending:
        each, length = pending.pop()
        if isinstance(each, dict):
            pointers[id(each)] = length
            nested = nested or ("$schema" in each and each is not schema)
            pending.extend((value, length + 1 + _escaped(key)) for key, value in each.items())
        elif isinstance(each, list):
            pointers[id(each)] = length
            pending.extend((item, length + 1 + len(str(at))) for at, item in enumerate(each))
    return pointers, nested


def _escaped(name: str) -> int:
    """The length of *name* in a JSON pointer, ``~`` and ``/`` escaped."""
    return len(name) + name.count("~") + name.count("/")


@cache
def _held_weights() -> dict[int, int]:
    """What a compile of each object of the meta-schemas jsonschema-rs
    holds weighs, by id: its dialect's :data:`_META_WEIGHTS`."""
    from jsonschema_specifications import REGISTRY

    weights: dict[int, int] = {}
    for uri in REGISTRY:
        weight = next((each for prefix, each in _META_WEIGHTS if uri.startswith(prefix)), 0)
        pending = [REGISTRY.contents(uri)] if weight else []
        while pending:
            each = pending.pop()
            if isinstance(each, dict):
                weights[id(each)] = weight
                pending.extend(each.values())
            elif isinstance(each, list):
                pending.extend(each)
    return weights
