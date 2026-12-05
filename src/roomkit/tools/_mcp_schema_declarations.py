"""Where an MCP tool's output schema declares its resources and anchors
(RFC §21.2).

An identifier (``$id``, ``id`` in Draft 4) or an anchor declares something
only where the dialect read writes subschemas, as ``referencing`` crawls a
schema. Elsewhere, engines resolve by rules of their own, and would check a
result apart. So a schema is invalid where:

- a subschema written where the dialect writes none, which a reference's
  JSON pointer reaches or which one it reaches applies in place, writes an
  identifier: ``referencing`` does not hold it, while each engine resolves
  references from it, and the engines that crawl more places than
  ``referencing`` hold it (:func:`outside_subschemas`);
- two subschemas of one resource declare one anchor name: each engine takes
  a declarer of its own.

``referencing`` comes with the ``mcp`` extra: imported where it is used.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from urllib.parse import urljoin

_DEPENDENCIES = frozenset({"draft-04", "draft-06", "draft-07"})
"""The dialects where ``dependencies`` holds schemas."""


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
            if not isinstance(anchor.name, str):
                # No reference can name it: the meta-schema check, or none.
                continue
            if declarers.setdefault((uri, anchor.name), id(contents)) != id(contents):
                return anchor.name
    return None


def outside_subschemas(specification: Any, base: str, schema: Any) -> set[int]:
    """The objects *schema* holds that its crawl finds as no subschema,
    by ``id``: written where their dialect writes none, or below."""
    declared = {id(contents) for _, _, contents in declarations(specification, base, schema)}
    outside: set[int] = set()
    pending = [schema]
    while pending:
        each = pending.pop()
        if isinstance(each, dict):
            if id(each) not in declared:
                outside.add(id(each))
            pending.extend(each.values())
        elif isinstance(each, list):
            pending.extend(each)
    return outside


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
