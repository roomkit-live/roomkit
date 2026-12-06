"""How often jsonschema-rs compiles an MCP tool's output schema's subschemas
(RFC §21.2).

jsonschema-rs compiles a reference's target once for each dynamic scope that
reaches it: the resources a reference left on its way, in order. Resources
referencing one another, two by two over a few levels, double the scopes at
each level, with no gathering anywhere. So the reading walks the schema as
jsonschema-rs compiles it, and counts:

- a compile is of a reference's target, resolved where the reference is
  written, named by its subschema and, for a JSON pointer, that pointer as
  written: one target named two ways compiles twice. It compiles the
  subschemas the target applies, in the order the schema writes them, each
  reference as it comes;
- a ``$recursiveRef`` other than ``#``, and a ``$dynamicRef`` naming a
  document (its value not starting with ``#``), also compile what they
  name, as a ``$ref`` written there with the same value does: roomkit-rs's
  engine is given one;
- a reference adds the resource it is written in to the scope when it lands
  in another resource or names another document, or when the scope is empty;
  a subschema starting another resource adds the one applying it, unless it
  heads the scope already. The root compiles in the empty scope, as the
  target of a reference to it;
- a target is compiled once per scope; one reached again while it compiles,
  in a scope binding no dynamic anchor name its own did not, closes a cycle
  and compiles nothing;
- a ``$dynamicRef`` whose target declares its anchor lands on the outermost
  declarer in its resource and the scope, and adds its resource to the scope
  only when it lands in another one and declares a name the scope does not;
  a ``$recursiveRef`` to a ``$recursiveAnchor: true`` lands on the outermost
  resource in the scope whose root declares it, or on its target where none
  does.

Each compile of a subschema beyond its first adds its weight: what
compiling it weighs (:attr:`~roomkit.tools._mcp_schema_graph.Node.weight`),
plus what its gatherings count; its first compile adds what building its
locations weighs (:attr:`~roomkit.tools._mcp_schema_graph.Node.located`).
A subschema of a document other than the schema adds its weight at each
compile, the first too. A schema declaring
dynamic anchors also adds, for each scope the walk makes, the anchor names
it binds; for each dynamic resolution, the resources it searches; and for
each landing in another resource, the names the reference's own declares:
the work of comparing and resolving them, which keeps the walk's own work
within the count.
"""

from __future__ import annotations

from roomkit.tools._mcp_schema_graph import RECURSIVE, Graph, Reference

_EMPTY = 0
"""The empty scope."""

Target = tuple[int, str | None]
"""A compile's target: its subschema and the pointer naming it, if any."""


def recompiles(graph: Graph, weights: list[int], limit: int) -> int:
    """What compiling *graph*'s subschemas beyond once each costs, as
    jsonschema-rs compiles them, each weighing as *weights* says; past
    *limit*, any count past it."""
    return _Walk(graph, weights, limit).run()


class _Walk:
    """The walk, each compile's subschemas on a stack of their own."""

    def __init__(self, graph: Graph, weights: list[int], limit: int) -> None:
        self._nodes = graph.nodes
        self._anchors = graph.anchors
        self._declarers = graph.declarers
        self._weights = weights
        self._limit = limit
        self._count = 0
        # Scopes, interned: each the scope it extends, the resource it adds,
        # and the anchor names it binds.
        self._parent = [_EMPTY]
        self._head = [-1]
        self._bound: list[frozenset[str]] = [frozenset()]
        self._interned: dict[tuple[int, int], int] = {}
        self._compiled: set[tuple[Target, int]] = set()
        self._compiling: dict[Target, list[int]] = {}
        # A subschema of a document other than the schema weighs at each
        # compile, the first too.
        self._seen = {at for at, node in enumerate(graph.nodes) if node.held}

    def run(self) -> int:
        root: Target = (0, None)
        entered = self._push(_EMPTY, self._nodes[0].resource)
        self._compiled.add((root, entered))
        self._compiling[root] = [entered]
        stack: list[list[int]] = [[0, _EMPTY, 0, 1]]
        targets: list[Target] = [root]
        self._visit(0)
        while stack and self._count <= self._limit:
            frame = stack[-1]
            node, scope, step, owns = frame
            steps = self._nodes[node].steps
            if step == len(steps):
                stack.pop()
                if owns:
                    self._compiling[targets.pop()].pop()
                continue
            frame[2] = step + 1
            child = steps[step]
            if isinstance(child, int):
                stack.append([child, self._descend(node, child, scope), 0, 0])
                self._visit(child)
                continue
            target, entered = self._land(node, scope, child)
            if self._enter(target, entered):
                stack.append([target[0], entered, 0, 1])
                targets.append(target)
                self._visit(target[0])
        return self._count

    def _visit(self, node: int) -> None:
        if node in self._seen:
            self._count += self._weights[node]
        else:
            # Its locations weigh at its first compile too.
            self._count += self._nodes[node].located
            self._seen.add(node)

    def _enter(self, target: Target, scope: int) -> bool:
        """Whether *target* compiles in *scope*: not compiled there yet, nor
        closing a cycle on itself."""
        if (target, scope) in self._compiled:
            return False
        compiling = self._compiling.setdefault(target, [])
        # The innermost compile of it binds the most names of those under way.
        if compiling and len(self._bound[compiling[-1]]) == len(self._bound[scope]):
            return False
        self._compiled.add((target, scope))
        compiling.append(scope)
        return True

    def _descend(self, node: int, child: int, scope: int) -> int:
        """The scope *child*, applied by *node*, compiles in."""
        here = self._nodes[node].resource
        if self._nodes[child].resource == here or self._head[scope] == here:
            return scope
        return self._push(scope, here)

    def _land(self, node: int, scope: int, reference: Reference) -> tuple[Target, int]:
        """Where *reference*, written in *node*, lands, and in what scope."""
        here = self._nodes[node].resource
        if reference.anchor is None:
            there = self._nodes[reference.target].resource
            leaves = there != here or reference.other_document
            return (reference.target, reference.pointer), self._move(scope, here, leaves)
        landing, found = reference.target, None
        searched = (
            [here, *self._scope(scope)] if reference.anchor != RECURSIVE else self._scope(scope)
        )
        self._count += len(searched)
        for resource in searched:
            # Innermost first: the last found is the outermost.
            declarer = self._declarers.get((resource, reference.anchor))
            if declarer is not None:
                landing, found = declarer, resource
        if reference.anchor == RECURSIVE:
            leaves = self._nodes[landing].resource != here
            return (landing, None), self._move(scope, here, leaves)
        landed = found if found is not None else self._nodes[reference.target].resource
        leaves = landed != here and self._binds_more(scope, here)
        return (landing, None), self._move(scope, here, leaves)

    def _binds_more(self, scope: int, resource: int) -> bool:
        """Whether *resource* declares a dynamic anchor name *scope* does not
        bind; each name it declares counted, as compared."""
        declared = self._anchors.get(resource, frozenset())
        self._count += len(declared)
        return not declared <= self._bound[scope]

    def _move(self, scope: int, here: int, leaves: bool) -> int:
        return self._push(scope, here) if scope == _EMPTY or leaves else scope

    def _scope(self, scope: int) -> list[int]:
        """The resources of *scope*, innermost first."""
        resources = []
        while scope != _EMPTY:
            resources.append(self._head[scope])
            scope = self._parent[scope]
        return resources

    def _push(self, scope: int, resource: int) -> int:
        """*scope* with *resource* added, interned."""
        pushed = self._interned.get((scope, resource))
        if pushed is not None:
            return pushed
        bound = self._bound[scope]
        declared = self._anchors.get(resource)
        if declared and not declared <= bound:
            bound = bound | declared
        pushed = self._interned[(scope, resource)] = len(self._parent)
        self._parent.append(scope)
        self._head.append(resource)
        self._bound.append(bound)
        self._count += len(bound)
        return pushed
