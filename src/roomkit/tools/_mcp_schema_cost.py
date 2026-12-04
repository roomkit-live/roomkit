"""What checking a result against an MCP tool's output schema costs (RFC §21.2).

A server writes both the schema and the result, and some schemas make the
engine's check exponential: subschemas that each apply the next one twice, a
recursion that applies itself twice at each member it steps into, nested
``unevaluatedProperties`` that each gather what the others evaluate. The cost
is counted before the engine runs, from the schema and the result alone, by a
rule roomkit-rs keeps too, whatever either engine evaluates or skips:

- a subschema applied to a value counts one, a boolean one included, plus what
  it applies in turn, to that value or to its members and items, in the
  dialect the schema is read in (:mod:`~roomkit.tools._mcp_schema_graph`);
- every branch of ``allOf``, ``anyOf``, ``oneOf`` and ``not`` counts, and
  ``if`` with the costlier of ``then`` and ``else``;
- ``patternProperties`` applies to every member, ``additionalProperties`` to
  every member ``properties`` does not name, ``contains`` and
  ``unevaluatedItems`` to every item;
- a reference counts its target; one whose fragment names an anchor that
  subschemas declare as ``$dynamicAnchor`` (2020-12) counts the costliest of
  its target and theirs; a ``$recursiveRef`` (2019-09) the costliest of its
  resource's root and the subschemas declaring ``$recursiveAnchor: true``;
- a meta-schema the host holds counts 64 for each value it applies to (the
  value and every value it holds), a document not held one;
- the subschemas a cycle of references joins at one place of the result count
  once each per entry into the cycle;
- a subschema writing ``unevaluatedProperties``, applied to an object, or
  ``unevaluatedItems``, applied to an array, counts again what gathering what
  was evaluated applies, as both engines do. From that subschema, the
  gathering follows each reference without counting it again; each subschema
  applied in place otherwise (by ``allOf``, ``anyOf``, ``oneOf``, ``not``,
  ``if``, ``then``, ``else`` or a dependent schema) counts again, with what
  it applies, and is gathered in turn; ``additionalProperties`` and
  ``unevaluatedProperties`` count again on every member, ``contains`` and
  ``unevaluatedItems`` on every item. A boolean or a document not held
  gathers nothing; a meta-schema the host holds counts 64 per value again.

Two bounds follow. As a schema is read, the subschemas writing
``unevaluatedProperties`` or ``unevaluatedItems``, each applied to a value that
holds nothing, count at most :data:`BASE` plus :data:`PER` for each subschema
read, and none of them reaches a cycle at one place. As a result is checked, it
counts at most :data:`BASE` plus :data:`PER` for each value it holds. The
verdict is read on the count, which only grows: no order of evaluation
changes it.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from roomkit.tools._mcp_schema_graph import HELD, LEAF, Node, components, read_nodes

BASE = 100_000
"""What any reading or check may count."""

PER = 300
"""What each subschema read, or each value of the result, adds to the bound."""

META = 64
"""What a meta-schema the host holds counts for each value it applies to."""

_EMPTY = object()
"""The value a reading counts on: it holds nothing, and both gatherings apply
to it."""

_UNBOUNDED = 1 << 62
"""A bound no count reaches, for a measurement."""

_COST, _GATHER = 0, 1
"""What a task counts: a component applied to a value, or a node's gathering."""

_Term = tuple[int, int, Any]
"""A task's kind, its node, the value it applies to."""

_Group = tuple[bool, list[list[_Term]]]
"""Whether only the costliest option counts, and the options, each the sum of
its terms."""


class _TooCostlyError(Exception):
    """A count past its bound, or one that never ends."""


class SchemaCost:
    """What an output schema's subschemas apply, read once per listing."""

    def __init__(self, nodes: list[Node]) -> None:
        self._nodes = nodes
        self._component, self._members = components(nodes)
        self._sizes: dict[int, int] = {}

    def unread(self) -> str | None:
        """Why the schema is too costly to check, or ``None``."""
        limit = BASE + PER * len(self._nodes)
        try:
            self._gathered(limit)
        except _TooCostlyError:
            return f"it is too costly to check (more than {limit} subschema applications)"
        return None

    def gathered(self) -> int | None:
        """What reading the schema counts, unbounded, or ``None`` where a
        gathering reaches a cycle: for a test or a measurement."""
        try:
            return self._gathered(_UNBOUNDED)
        except _TooCostlyError:
            return None

    def _gathered(self, limit: int) -> int:
        """What the subschemas gathering what was evaluated count, each on a
        value that holds nothing, raising past *limit* or where one reaches
        a cycle."""
        cyclic = self._reaches_a_cycle()
        memo: dict[tuple[int, int, int], int] = {}
        total = 0
        for node, read in enumerate(self._nodes):
            if not (read.gathers_members or read.gathers_items):
                continue
            if cyclic[self._component[node]]:
                raise _TooCostlyError
            total += self._count(node, _EMPTY, limit, memo)
            if total > limit:
                raise _TooCostlyError
        return total

    def checked(self, result: Any) -> str | None:
        """Why checking *result* is too costly, or ``None``."""
        limit = BASE + PER * _values(result)
        try:
            self._count(0, result, limit, {})
        except _TooCostlyError:
            return f"checking this result is too costly (more than {limit} subschema applications)"
        return None

    def count(self, result: Any) -> int:
        """What checking *result* counts, unbounded: for a test or a measurement."""
        return self._count(0, result, _UNBOUNDED, {})

    def _reaches_a_cycle(self) -> list[bool]:
        """Whether each component is a cycle, or reaches one in place."""
        cyclic = [len(members) > 1 for members in self._members]
        # A component comes after every component it reaches.
        for component, members in enumerate(self._members):
            for node in members:
                for target in self._nodes[node].in_place():
                    reached = self._component[target]
                    if reached == component or cyclic[reached]:
                        cyclic[component] = True
        return cyclic

    def _count(
        self, node: int, value: Any, limit: int, memo: dict[tuple[int, int, int], int]
    ) -> int:
        """What *node* applied to *value* counts, raising past *limit*.

        Each task (a component applied to a value, a node's gathering on a
        value) is counted once, after the tasks it waits for, without
        recursion: references and a result's members may nest as deep as a
        message allows. A task waits for itself only where the count never
        ends.
        """
        first: _Term = (_COST, node, value)
        stack: list[tuple[_Term, list[_Group] | None]] = [(first, None)]
        waiting: set[tuple[int, int, int]] = set()
        while stack:
            task, groups = stack.pop()
            key = self._key(task)
            if key in memo:
                continue
            if groups is None:
                groups = list(self._groups(task))
                missing = [
                    term
                    for _, options in groups
                    for option in options
                    for term in option
                    if self._waits(task, term) and self._key(term) not in memo
                ]
                if missing:
                    if key in waiting:
                        raise _TooCostlyError
                    waiting.add(key)
                    stack.append((task, groups))
                    stack.extend((term, None) for term in missing)
                    continue
            waiting.discard(key)
            memo[key] = self._total(task, groups, memo, limit)
        return memo[self._key(first)]

    def _key(self, term: _Term) -> tuple[int, int, int]:
        """What a task is counted under: a component, or a node's gathering,
        on a value."""
        kind, node, value = term
        return (kind, self._component[node] if kind == _COST else node, id(value))

    def _waits(self, task: _Term, term: _Term) -> bool:
        """Whether *task* waits for *term*: not for a leaf, a meta-schema,
        or a member of the component it counts, which counts once."""
        kind, node, _ = term
        if node < 0:
            return False
        same = self._component[node] == self._component[task[1]]
        return not (kind == _COST and task[0] == _COST and same)

    def _total(
        self,
        task: _Term,
        groups: list[_Group],
        memo: dict[tuple[int, int, int], int],
        limit: int,
    ) -> int:
        kind, node, _ = task
        total = len(self._members[self._component[node]]) if kind == _COST else 0
        for costliest, options in groups:
            counts = [sum(self._known(task, term, memo) for term in option) for option in options]
            total += max(counts, default=0) if costliest else sum(counts)
            if total > limit:
                raise _TooCostlyError
        return total

    def _known(self, task: _Term, term: _Term, memo: dict[tuple[int, int, int], int]) -> int:
        """What *term* counts, the tasks *task* waits for counted already."""
        kind, node, value = term
        if node == LEAF:
            return 1 if kind == _COST else 0
        if node == HELD:
            return META * self._size(value)
        return memo[self._key(term)] if self._waits(task, term) else 0

    def _groups(self, task: _Term) -> Iterator[_Group]:
        """What *task* counts, in groups."""
        kind, node, value = task
        if kind == _GATHER:
            yield from _gathering(self._nodes[node], value)
            return
        for member in self._members[self._component[node]]:
            read = self._nodes[member]
            yield from _applied(read, value)
            passes = int(read.gathers_members and (isinstance(value, dict) or value is _EMPTY))
            passes += int(read.gathers_items and (isinstance(value, list) or value is _EMPTY))
            for _ in range(passes):
                yield (False, [[(_GATHER, member, value)]])

    def _size(self, value: Any) -> int:
        """How many values *value* holds, itself included."""
        if not isinstance(value, dict | list):
            return 1
        size = self._sizes.get(id(value))
        if size is None:
            size = self._sizes[id(value)] = _values(value)
        return size


def schema_cost(specification: Any, resolver: Any, schema: Any) -> SchemaCost | None:
    """What *schema* applies, read in *specification* from *resolver*, the
    root's; ``None`` for a boolean schema, which applies nothing."""
    if not isinstance(schema, dict):
        return None
    return SchemaCost(read_nodes(specification, resolver, schema))


def _applied(read: Node, value: Any) -> Iterator[_Group]:
    """What *read* applies to *value*: a component's task holds a node's
    component, its terms name nodes, which count by their component."""
    for group in read.groups:
        yield (group.costliest, [[(_COST, target, value)] for target in group.targets])
    if isinstance(value, dict):
        for name, target in read.dependent:
            if name in value:
                yield (False, [[(_COST, target, value)]])
        yield from _member_groups(read, value)
    elif isinstance(value, list):
        yield (
            False,
            [[(_COST, target, value[at])] for at, target in read.at_index if at < len(value)],
        )
        for after, target in read.from_index:
            yield (False, [[(_COST, target, item)] for item in value[after:]])


def _member_groups(read: Node, value: dict[str, Any]) -> Iterator[_Group]:
    """What *read* applies to the members of the object *value*."""
    yield (False, [[(_COST, target, value[name])] for name, target in read.named if name in value])
    for target in read.every_member:
        yield (False, [[(_COST, target, member)] for member in value.values()])
    for named, target in read.other_members:
        yield (
            False,
            [[(_COST, target, member)] for key, member in value.items() if key not in named],
        )
    for target in read.names:
        yield (False, [[(_COST, target, key)] for key in value])


def _gathering(read: Node, value: Any) -> Iterator[_Group]:
    """What gathering what *read* evaluated applies again to *value*."""
    for group in read.groups:
        options = [
            [(_GATHER, target, value)]
            if group.reference
            else [(_COST, target, value), (_GATHER, target, value)]
            for target in group.targets
        ]
        yield (group.costliest, options)
    if isinstance(value, dict):
        for name, target in read.dependent:
            if name in value:
                yield (False, [[(_COST, target, value), (_GATHER, target, value)]])
        for target in read.regathered_members:
            yield (False, [[(_COST, target, member)] for member in value.values()])
    elif isinstance(value, list):
        for target in read.regathered_items:
            yield (False, [[(_COST, target, item)] for item in value])


def _values(value: Any) -> int:
    """How many values *value* holds, itself included: its members' and items'
    values, not their names."""
    count = 0
    pending = [value]
    while pending:
        each = pending.pop()
        count += 1
        if isinstance(each, dict):
            pending.extend(each.values())
        elif isinstance(each, list):
            pending.extend(each)
    return count
