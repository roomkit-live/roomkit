"""How an MCP tool's output schema is read before a result is checked (RFC §21.2).

The rule (RK-21.2-062), which roomkit-rs keeps with its own engine:

- the dialect is the one whose URI ``$schema`` names exactly (an empty
  fragment allowed), Draft 4 to 2020-12; none, or any other URI, reads as
  2020-12, with a warning; Draft 3 is not read: a schema naming it, at its root
  or in a subschema, or writing a reference to its meta-schema, is invalid;
- formats are not checked, neither in the result nor in the schema;
- references resolve within the schema and the meta-schemas of the dialects
  read, nothing fetched. One with a fragment (a JSON pointer, an anchor) that
  names nothing, in the schema or in a document not held, invalidates the
  schema whether a result reaches it or not, wherever the dialect applies a
  subschema to a result: from the root and through what the references reach,
  a document the schema embeds included; not a definition no such reference
  reaches, a ``then`` or ``else`` without ``if``, the siblings of a ``$ref``
  before 2019-09, ``contentSchema``, an example or an annotation. A reference
  that is no URI reference invalidates the schema wherever a subschema writes
  it. One naming a whole document not held fails only where a result reaches
  it;
- a schema whose gatherings of what was evaluated would cost past a bound
  is refused as it is read (:mod:`~roomkit.tools._mcp_schema_cost`); a
  result whose check runs past its budget fails, the check stopped there
  (:mod:`~roomkit.tools._mcp_check_budget`).

A provider reads each tool's schema once per listing (:func:`read_schema`),
then checks each result against that reading. ``jsonschema`` and
``referencing`` come with the ``mcp`` extra: imported where they are used.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin, urlsplit

from roomkit.tools._mcp_counted_validator import counted
from roomkit.tools._mcp_schema_cost import too_costly_to_read

logger = logging.getLogger("roomkit.tools.mcp")

_DRAFT_3 = "http://json-schema.org/draft-03/schema"

_DIALECTS = {
    "http://json-schema.org/draft-04/schema": "Draft4Validator",
    "http://json-schema.org/draft-06/schema": "Draft6Validator",
    "http://json-schema.org/draft-07/schema": "Draft7Validator",
    "https://json-schema.org/draft/2019-09/schema": "Draft201909Validator",
    "https://json-schema.org/draft/2020-12/schema": "Draft202012Validator",
}
"""The dialects read, by the URI ``$schema`` names them with (an empty
fragment, ``#``, allowed), and the validator of each; any other is unknown."""

_REFERENCES = {
    "draft-04": ("$ref",),
    "draft-06": ("$ref",),
    "draft-07": ("$ref",),
    "draft2019-09": ("$ref", "$recursiveRef"),
    "draft2020-12": ("$ref", "$dynamicRef"),
}
"""The keywords that reference a schema, in each dialect."""

_REF_ALONE = frozenset({"draft-04", "draft-06", "draft-07"})
"""Where a ``$ref`` makes its siblings unread, and ``dependencies`` is a keyword."""

_DEFINITIONS = ("$defs", "definitions")
_NOT_APPLIED = ("contentSchema",)

_URI_REFERENCE = re.compile(r"(?:[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=]|%[0-9A-Fa-f]{2})*")
"""The characters RFC 3986 lets a URI reference hold, percent escapes whole."""

_SHOWN = 256
"""How much of a reference, or of a dialect, a message or a warning shows."""


class _UnreadError(Exception):
    """Why a schema is invalid, in a message that names what made it so."""


@dataclass(frozen=True, slots=True)
class SchemaReading:
    """An output schema as read: the validator a result is checked with, or
    why the schema is invalid (``Invalid schema for tool …``)."""

    validator: Any = None
    invalid: str | None = None


def read_schema(name: str, schema: Any) -> SchemaReading:
    """Read *schema*, the output schema tool *name* was listed with."""
    from jsonschema import SchemaError

    try:
        validator, specification = _dialect(name, schema)
        validator.check_schema(schema, format_checker=None)
        registry, resolver = _check_references(schema, specification)
        too_costly = too_costly_to_read(specification, resolver, schema)
        if too_costly is not None:
            return SchemaReading(invalid=too_costly)
        # The resolver of the root in the registry crawled once: built from
        # the registry, jsonschema would crawl the root again at each anchor
        # a dynamic reference misses.
        checking = counted(validator)(schema, registry=registry, _resolver=resolver)
        return SchemaReading(validator=checking)
    except SchemaError as error:
        return SchemaReading(invalid=error.message[:_SHOWN])
    except _UnreadError as error:
        return SchemaReading(invalid=str(error))
    except RecursionError:
        return SchemaReading(invalid="it nests too deep to be read")


def _dialect(name: str, schema: Any) -> tuple[Any, Any]:
    """The validator class reading *schema*, and its ``referencing`` dialect."""
    import jsonschema
    from referencing.jsonschema import DRAFT202012, specification_with

    dialect = schema.get("$schema") if isinstance(schema, dict) else None
    if not isinstance(dialect, str):
        return jsonschema.Draft202012Validator, DRAFT202012
    uri = dialect.removesuffix("#")
    if uri == _DRAFT_3:
        raise _UnreadError(f"JSON Schema Draft 3 is not read ({dialect!r})")
    validator = _DIALECTS.get(uri)
    if validator is None:
        logger.warning(
            "MCP tool %r: its output schema names an unknown dialect (%r); read as 2020-12",
            name,
            dialect[:_SHOWN],
        )
        return jsonschema.Draft202012Validator, DRAFT202012
    return getattr(jsonschema, validator), specification_with(uri)


def _check_references(schema: Any, specification: Any) -> tuple[Any, Any]:
    """Check what every subschema writes, then resolve the references where
    *schema* is applied to a result; the registry, crawled once, its reading
    and its check resolve references in, and the resolver of its root."""
    from jsonschema_specifications import REGISTRY
    from referencing import Registry
    from referencing.exceptions import Unresolvable

    keywords = _REFERENCES[specification.name]
    for subschema in _subschemas(specification, schema):
        _check_written(subschema, keywords)
    resource = specification.create_resource(schema)
    base = resource.id() or ""
    try:
        # Anchors found once, not at each lookup.
        try:
            own = Registry().with_resource(base, resource).crawl()
        except (AttributeError, TypeError):
            own = _crawled(specification, base, schema)
        resolver = REGISTRY.combine(own).resolver(base_uri=base)
        _resolve_applied(specification, keywords, resolver, schema)
    except Unresolvable as error:
        raise _UnreadError(f"a reference names nothing ({_shown(error)})") from error
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        raise _UnreadError(f"a reference cannot be read ({type(error).__name__})") from error
    return own, resolver


def _crawled(specification: Any, base: str, schema: Any) -> Any:
    """The registry ``referencing``'s crawl builds, for a schema that crawl
    fails on: Draft 4-7 ``dependencies`` holding a schema before an array, a
    value no schema where a dialect writes one (``items: true`` in Draft 4,
    a number in ``$defs``).
    Every document a subschema embeds is registered at its ``$id``, and
    every anchor at the document declaring it, as that crawl does, the
    schemas of ``dependencies`` read whatever the kind of the values beside
    them."""
    import attrs
    from referencing import Registry
    from rpds import HashTrieMap

    resources = {base: specification.create_resource(schema)}
    anchors: dict[tuple[str, str], Any] = {}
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
            resources[uri] = resource
        for anchor in resource.anchors():
            anchors[uri, anchor.name] = anchor
        for each in _written_in(dialect, contents):
            pending.append((uri, dialect.detect(each), each))
    # As referencing's crawl builds its registry.
    return attrs.evolve(Registry(), resources=HashTrieMap(resources), anchors=HashTrieMap(anchors))


def _written_in(dialect: Any, contents: dict[str, Any]) -> Iterator[Any]:
    """The subschemas *contents* writes in *dialect*, as ``referencing``
    finds them, the object values of Draft 4-7 ``dependencies`` all
    included."""
    dependencies = contents.get("dependencies")
    if dialect.name not in _REF_ALONE or not isinstance(dependencies, dict):
        yield from dialect.subresources_of(contents)
        return
    written = {key: value for key, value in contents.items() if key != "dependencies"}
    yield from dialect.subresources_of(written)
    yield from (value for value in dependencies.values() if isinstance(value, dict))


def _check_written(subschema: dict[str, Any], keywords: tuple[str, ...]) -> None:
    """Refuse what a subschema writes that no reading accepts: Draft 3 named,
    a reference that is no URI reference, one to Draft 3's meta-schema."""
    dialect = subschema.get("$schema")
    if isinstance(dialect, str) and dialect.removesuffix("#") == _DRAFT_3:
        raise _UnreadError(f"JSON Schema Draft 3 is not read ({dialect[:_SHOWN]!r})")
    for keyword in keywords:
        reference = subschema.get(keyword)
        if not isinstance(reference, str):
            continue
        _check_syntax(reference)
        if reference.partition("#")[0].removesuffix("#") == _DRAFT_3:
            raise _UnreadError(f"JSON Schema Draft 3 is not read ({reference[:_SHOWN]!r})")


def _resolve_applied(
    specification: Any, keywords: tuple[str, ...], resolver: Any, schema: Any
) -> None:
    """Walk the subschemas the dialect applies, from the root and through the
    references, resolving each reference met."""
    pending: list[tuple[Any, Any]] = [(resolver, schema)]
    read: set[int] = set()
    while pending:
        resolver, contents = pending.pop()
        if not isinstance(contents, dict) or id(contents) in read:
            continue
        read.add(id(contents))
        for keyword in keywords:
            reference = contents.get(keyword)
            if isinstance(reference, str):
                reached = _reach(resolver, reference)
                if reached is not None:
                    pending.append((reached.resolver, reached.contents))
        if specification.name in _REF_ALONE and "$ref" in contents:
            # Its siblings are not read in these dialects.
            continue
        for subresource in _applied_subresources(specification, contents):
            pending.append((resolver.in_subresource(subresource), subresource.contents))


def _reach(resolver: Any, reference: str) -> Any:
    """What *reference* reaches, or ``None`` for a whole document not held,
    which only a result that reaches it fails."""
    from referencing.exceptions import Unresolvable

    if reference.partition("#")[2]:
        return resolver.lookup(reference)
    try:
        return resolver.lookup(reference)
    except Unresolvable:
        # A whole document the host does not hold.
        return None


def _applied_subresources(specification: Any, contents: dict[str, Any]) -> Iterator[Any]:
    """The subschemas of *contents* its dialect applies to a result."""
    rest = {
        key: value
        for key, value in contents.items()
        if key not in _DEFINITIONS and key not in _NOT_APPLIED
    }
    if "if" not in rest:
        rest.pop("then", None)
        rest.pop("else", None)
    dependencies = rest.pop("dependencies", None)
    for subresource in specification.create_resource(rest).subresources():
        if isinstance(subresource.contents, dict):
            yield subresource
    if specification.name in _REF_ALONE and isinstance(dependencies, dict):
        # A schema dependency, whatever the kind of the dependencies before it.
        for value in dependencies.values():
            if isinstance(value, dict):
                yield specification.create_resource(value)


def _subschemas(specification: Any, schema: Any) -> Iterator[dict[str, Any]]:
    """Every subschema *schema* writes, definitions and unapplied ones
    included, ``dependencies`` read whatever the kind of its first value."""
    pending = [schema]
    while pending:
        contents = pending.pop()
        if not isinstance(contents, dict):
            continue
        yield contents
        written = {key: value for key, value in contents.items() if key != "dependencies"}
        resource = specification.create_resource(written)
        pending.extend(sub.contents for sub in resource.subresources())
        dependencies = contents.get("dependencies")
        if isinstance(dependencies, dict):
            pending.extend(dependencies.values())


def _check_syntax(reference: str) -> None:
    if _URI_REFERENCE.fullmatch(reference) is None or reference.count("#") > 1:
        raise _UnreadError(f"a reference is no URI reference ({reference[:_SHOWN]!r})")
    try:
        urlsplit(reference)
    except ValueError as error:
        raise _UnreadError(f"a reference is no URI reference ({reference[:_SHOWN]!r})") from error


def _shown(error: Exception) -> str:
    """The reference an ``Unresolvable`` names, without the document it was
    looked up in."""
    reference = getattr(error, "ref", None)
    if isinstance(reference, str):
        return repr(reference[:_SHOWN])
    return type(error).__name__
