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
  ``dependentSchemas`` (and of ``dependencies``, read with every dialect),
  and the target of a reference; a dynamic reference
  (``$dynamicRef`` with an anchor's name, ``$recursiveRef``) the costliest
  of its target and the subschemas declaring that anchor (as
  ``$dynamicAnchor``, or ``$recursiveAnchor: true``). A boolean, or a
  document other than the schema, counts one; ``not`` is not followed;
- the subschemas read are the objects the root applies, in its dialect, and
  those the references reach or a dynamic reference may land on: not a
  definition, ``contentSchema``, or a ``then`` or ``else`` without ``if``;
  a ``$ref``'s siblings are read in every dialect;
- a schema with a subschema below its root writing its own ``$schema`` is
  read with every dialect's keywords (:mod:`~roomkit.tools._mcp_schema_graph`).

The schema is too costly to check when that count passes :data:`BASE` plus
:data:`PER` for each subschema read, or when a subschema writing either
keyword reaches a cycle in place. Each subschema is counted once, the
landings of one anchor once for every reference to it: the count's own work
is linear in the subschemas read.
"""

from __future__ import annotations

from typing import Any

from roomkit.tools._mcp_schema_graph import LEAF, Node, components, read_nodes

BASE = 100_000
"""What any reading may count."""

PER = 300
"""What each subschema read adds to the bound."""

_UNBOUNDED = 1 << 62
"""A bound no count reaches, for a measurement."""


def too_costly_to_read(specification: Any, resolver: Any, schema: Any) -> str | None:
    """Why *schema*, read in *specification* from *resolver*, the root's, is
    too costly to check, or ``None``."""
    if not isinstance(schema, dict):
        return None
    nodes = read_nodes(specification, resolver, schema)
    limit = BASE + PER * sum(not node.landings for node in nodes)
    total = _gathered(nodes, limit)
    if total is None or total > limit:
        return f"it is too costly to check (more than {limit} subschema applications)"
    return None


def gathered(specification: Any, resolver: Any, schema: dict[str, Any]) -> int | None:
    """What reading *schema* counts, unbounded, or ``None`` where a
    gathering reaches a cycle: for a test or a measurement."""
    return _gathered(read_nodes(specification, resolver, schema), _UNBOUNDED)


def _gathered(nodes: list[Node], limit: int) -> int | None:
    """What the subschemas gathering what was evaluated count, ``None``
    where one reaches a cycle; past *limit*, any count past it."""
    counts = _reached(nodes, limit)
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
