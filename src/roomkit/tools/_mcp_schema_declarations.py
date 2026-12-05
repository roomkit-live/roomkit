"""Where an MCP tool's output schema declares its resources and anchors
(RFC §21.2).

An identifier (``$id``, ``id`` in Draft 4) or an anchor declares something
only where the dialect read writes subschemas, as ``referencing`` crawls a
schema. Elsewhere, engines resolve by rules of their own, and would check a
result apart. So a schema is invalid where:

- a reference's JSON pointer reaches an object writing an identifier where
  the dialect writes no subschema: ``referencing`` ignores that identifier,
  jsonschema-rs resolves the object's references from it;
- two subschemas of one resource declare one anchor name: each engine takes
  a declarer of its own.

``referencing`` comes with the ``mcp`` extra: imported where it is used.
"""

from __future__ import annotations

from collections.abc import Iterator
from enum import Enum, auto
from typing import Any
from urllib.parse import unquote, urljoin

from roomkit.tools._mcp_schema_graph import DECLARING, Shape

_DEPENDENCIES = frozenset({"draft-04", "draft-06", "draft-07"})
"""The dialects where ``dependencies`` holds schemas."""


class _At(Enum):
    """What a step of a JSON pointer reaches."""

    SCHEMA = auto()  # a subschema, where the dialect writes one
    HOLDING = auto()  # the array or object holding a keyword's subschemas
    DATA = auto()  # anything else


def declarations(
    specification: Any, base: str, schema: Any
) -> Iterator[tuple[str, Any, dict[str, Any]]]:
    """Each subschema *schema* writes where its dialect writes one, as
    ``referencing``'s crawl finds them: with the URI of the resource it is
    written in, and its ``referencing`` resource. The object values of Draft
    4-7 ``dependencies`` are all read, whatever the values beside them."""
    pending: list[tuple[str, Any, Any]] = [(base, specification, schema)]
    while pending:
        uri, dialect, contents = pending.pop()
        if not isinstance(contents, dict):
            # A boolean declares nothing; anything else is no schema, which
            # jsonschema reaches, or not, as it checks a result.
            continue
        resource = dialect.create_resource(contents)
        identifier = resource.id()
        if identifier is not None:
            uri = urljoin(uri, identifier)
        yield uri, resource, contents
        for each in _written_in(dialect, contents):
            pending.append((uri, dialect.detect(each), each))


def crawled(specification: Any, base: str, schema: Any) -> Any:
    """The registry ``referencing``'s crawl builds, for a schema that crawl
    fails on: Draft 4-7 ``dependencies`` holding a schema before an array, a
    value no schema where a dialect writes one (``items: true`` in Draft 4,
    a number in ``$defs``).
    Every document a subschema embeds is registered at its ``$id``, and
    every anchor at the document declaring it, as that crawl does."""
    import attrs
    from referencing import Registry
    from rpds import HashTrieMap

    resources = {base: specification.create_resource(schema)}
    anchors: dict[tuple[str, str], Any] = {}
    for uri, resource, _ in declarations(specification, base, schema):
        if resource.id() is not None:
            resources[uri] = resource
        for anchor in resource.anchors():
            anchors[uri, anchor.name] = anchor
    # As referencing's crawl builds its registry.
    return attrs.evolve(Registry(), resources=HashTrieMap(resources), anchors=HashTrieMap(anchors))


def declared_twice(specification: Any, base: str, schema: Any) -> str | None:
    """An anchor name two subschemas of one resource of *schema* declare,
    if any: ``$anchor``, ``$dynamicAnchor``, or an identifier that is a
    fragment alone before 2019-09."""
    declarers: dict[tuple[str, str], int] = {}
    for uri, resource, contents in declarations(specification, base, schema):
        for anchor in resource.anchors():
            if declarers.setdefault((uri, anchor.name), id(contents)) != id(contents):
                return anchor.name
    return None


def reaches_outside(specification: Any, resolver: Any, reference: str) -> bool:
    """Whether *reference*, resolved by *resolver*, reaches by its JSON
    pointer an object writing an identifier where the dialect writes no
    subschema."""
    document, _, fragment = reference.partition("#")
    if not fragment.startswith("/"):
        return False
    start = resolver.lookup(f"{document}#")
    contents, dialect, at = start.contents, specification.detect(start.contents), _At.SCHEMA
    try:
        for segment in unquote(fragment[1:]).split("/"):
            if isinstance(contents, list):
                contents = contents[int(segment)]
            else:
                segment = segment.replace("~1", "/").replace("~0", "~")
                contents = contents[segment]
            at = _step(at, DECLARING[dialect.name].get(segment), contents)
            if at is _At.SCHEMA and isinstance(contents, dict):
                dialect = dialect.detect(contents)
    except (LookupError, ValueError, TypeError):
        return False
    if at is _At.SCHEMA or not isinstance(contents, dict):
        return False
    return isinstance(dialect.create_resource(contents).id(), str)


def _step(at: _At, shape: Shape | None, reached: Any) -> _At:
    """What a step from *at* reaches: *reached*, held by a keyword of
    *shape* where *at* is a subschema."""
    schema = isinstance(reached, dict | bool)
    if at is _At.HOLDING:
        return _At.SCHEMA if schema else _At.DATA
    if at is _At.DATA or shape is None:
        return _At.DATA
    if shape in (Shape.EACH, Shape.NAMED) or (shape is Shape.EITHER and isinstance(reached, list)):
        return _At.HOLDING
    return _At.SCHEMA if schema else _At.DATA


def _written_in(dialect: Any, contents: dict[str, Any]) -> Iterator[Any]:
    """The subschemas *contents* writes in *dialect*, as ``referencing``
    finds them, the object values of Draft 4-7 ``dependencies`` all
    included."""
    dependencies = contents.get("dependencies")
    if dialect.name not in _DEPENDENCIES or not isinstance(dependencies, dict):
        yield from dialect.subresources_of(contents)
        return
    written = {key: value for key, value in contents.items() if key != "dependencies"}
    yield from dialect.subresources_of(written)
    yield from (value for value in dependencies.values() if isinstance(value, dict))
