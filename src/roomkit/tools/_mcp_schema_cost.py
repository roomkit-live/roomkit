"""What reading an MCP tool's output schema costs (RFC §21.2).

A subschema writing ``unevaluatedProperties`` or ``unevaluatedItems`` gathers
what the subschemas it reaches in place evaluated: jsonschema-rs builds, for
each, a tree of them, path by path, before anything is checked, and
``jsonschema`` walks it at each check. Nested ones that each reach the next
twice make it exponential. So, as a schema is read, a count, by a rule
roomkit-rs keeps too:

- each subschema writing ``unevaluatedProperties``, and each writing
  ``unevaluatedItems``, counts the subschemas it reaches in place, path by
  path: itself, then those of ``allOf``, ``anyOf`` and ``oneOf``, ``if``,
  ``then`` and ``else`` (both, beside an ``if``), every entry of
  ``dependentSchemas``, and the target of a reference; a dynamic reference
  (``$dynamicRef`` with an anchor's name, ``$recursiveRef``) the costliest
  of its target and the subschemas declaring that anchor (as
  ``$dynamicAnchor``, or ``$recursiveAnchor: true``) where some dialect
  writes subschemas, or under ``$defs``, ``definitions`` and
  ``contentSchema``, not under a keyword no dialect knows. A boolean, or a
  document other than the schema, counts one; ``not`` is not followed, nor
  ``dependencies``, which no gathering follows in either engine;
- the subschemas read are the objects the root applies, in its dialect, and
  those the references reach or a dynamic reference may land on: not a
  definition, ``contentSchema``, or a ``then`` or ``else`` without ``if``;
  a ``$ref``'s siblings are read in every dialect;
- a schema holding any object below its root with a member named
  ``$schema``, data included, is read whole with every dialect's keywords
  (:mod:`~roomkit.tools._mcp_schema_graph`).

To that count adds what compiling subschemas more than once costs, as
jsonschema-rs does: once for each dynamic scope reaching a reference's
target, and once for each way of naming it, each compile weighing what the
subschema holds; what building each compile's locations costs, the first
too; and what compiling a meta-schema a reference reaches costs, each time
(:mod:`~roomkit.tools._mcp_schema_walk`).

The schema is too costly to check when that count passes :data:`BASE` plus
:data:`PER` for each subschema read, or when a subschema writing either
keyword reaches a cycle in place.

It is too when one gathering applies too many others again. Before it looks
into a subschema of ``allOf``, ``anyOf``, ``oneOf`` or ``if``, a gathering
may apply it to the value, whole, the gatherings written in it included, as
jsonschema-rs does: nested gatherings that each go through one then multiply
a check by about 2.6 at each level, while the count above only adds. So each
subschema writing either keyword counts what its gathering applies again at
one value, in place, where that gathers in its turn, and may not pass
:data:`AGAIN` plus :data:`PER` for each subschema read
(:func:`applied_again`). A subschema that neither gathers nor reaches in
place one that does is left out: variants sharing a composed base, under one
gathering, add to a check and do not multiply it. A check here reads the
verdicts it kept instead (:mod:`~roomkit.tools._mcp_check_verdicts`): the
count is there for one schema to read the same in both.

Each subschema is counted once, the landings of one anchor once for every
reference to it, and the walk stops past the bound: the count's own work is
linear in the subschemas read.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from roomkit.tools._mcp_schema_graph import LEAF, Graph, Node, read_graph
from roomkit.tools._mcp_schema_walk import recompiles

BASE = 10_000
"""What any reading may count."""

AGAIN = 1_000
"""What one gathering may apply again, at one value: six nested ones above an
object stay under it, seven pass it. From ten, checking any result against
them spends a check's budget in roomkit-rs."""

PER = 10
"""What each subschema read adds to either bound."""


def too_costly_to_read(specification: Any, resolver: Any, schema: Any) -> str | None:
    """Why *schema*, read in *specification* from *resolver*, the root's, is
    too costly to check, or ``None``."""
    if not isinstance(schema, dict):
        return None
    graph = read_graph(specification, resolver, schema)
    read = PER * sum(not (node.landings or node.held) for node in graph.nodes)
    total = count(graph, BASE + read)
    if total is None or total > BASE + read:
        return _too_costly(BASE + read)
    if applied_again(graph, AGAIN + read) > AGAIN + read:
        return _too_costly(AGAIN + read)
    return None


def _too_costly(limit: int) -> str:
    return f"it is too costly to check (more than {limit} subschema applications)"


def count(graph: Graph, limit: int) -> int | None:
    """What reading *graph* counts: its gatherings, then what compiling its
    subschemas again costs (:mod:`~roomkit.tools._mcp_schema_walk`);
    ``None`` where a gathering reaches a cycle; past *limit*, any count past it."""
    counts = _reached(graph.nodes, limit)
    gathered = _gathered(graph.nodes, counts, limit)
    if gathered is None or gathered > limit:
        return gathered
    weights = [
        node.weight + node.gathers * (counts[at] or 0) for at, node in enumerate(graph.nodes)
    ]
    return gathered + recompiles(graph, weights, limit - gathered)


def applied_again(graph: Graph, limit: int) -> int:
    """The most one gathering of *graph* applies again at a value, where none
    reaches a cycle; past *limit*, any count past it.

    Each node counts twice, after what it reaches in place: what applying it
    to a value applies, itself included, with what the gathering it writes
    looks into and applies again; and what a gathering looking into it
    applies again, each target it tests that gathers, or reaches in place
    one that does, whole, then what looking into each target applies
    again."""
    nodes, past = graph.nodes, limit + 1
    if not any(node.gathers for node in nodes):
        return 0
    looked_into = _reached(nodes, limit)
    applied, again = [past] * len(nodes), [past] * len(nodes)
    gathering = [False] * len(nodes)
    for held in components(nodes)[1]:
        node, into = nodes[held[0]], looked_into[held[0]]
        if into is None:
            # In or reaching a cycle: no gathering reaches it.
            continue
        gathering[held[0]] = node.gathers > 0 or any(gathering[at] for at in node.in_place())
        repeated = sum(applied[at] for at in node.tested if at != LEAF and gathering[at])
        repeated += _costliest(node, again, leaf=0)
        whole = (0 if node.landings else 1) + _costliest(node, applied, leaf=1)
        if node.gathers:
            # Once: a value is an object or an array, each with its keyword.
            whole += into + repeated
        applied[held[0]], again[held[0]] = min(whole, past), min(repeated, past)
    return max(again[at] for at, node in enumerate(nodes) if node.gathers)


def _costliest(node: Node, counts: list[int], leaf: int) -> int:
    """What *node*'s targets count in *counts*, each group its costliest, a
    :data:`LEAF` *leaf*."""
    return sum(
        max((leaf if target == LEAF else counts[target] for target in group), default=0)
        for group in node.groups
    )


def _gathered(nodes: list[Node], counts: list[int | None], limit: int) -> int | None:
    """What the subschemas gathering what was evaluated count, ``None``
    where one reaches a cycle; past *limit*, any count past it."""
    total = 0
    for node, read in enumerate(nodes):
        if not read.gathers:
            continue
        count = counts[node]
        if count is None:
            return None
        total = min(total + read.gathers * count, limit + 1)
    return total


def _reached(nodes: list[Node], limit: int) -> list[int | None]:
    """What each node reaches in place, path by path, itself included;
    ``None`` for one in or reaching a cycle. Each counted once, after what
    it reaches; past *limit*, any count past it."""
    component, members = components(nodes)
    counts: list[int | None] = [None] * len(nodes)
    for held in members:
        if len(held) == 1:
            counts[held[0]] = _count(nodes, held[0], counts, limit)
    return counts


def _count(nodes: list[Node], node: int, counts: list[int | None], limit: int) -> int | None:
    read = nodes[node]
    total = 0 if read.landings else 1
    for group in read.groups:
        options: list[int] = []
        for target in group:
            count = 1 if target == LEAF else counts[target]
            if target == node or count is None:
                # A cycle, at this node or past it.
                return None
            options.append(count)
        total = min(total + max(options, default=0), limit + 1)
    return total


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
