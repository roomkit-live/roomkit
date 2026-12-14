"""How an MCP tool's output schema is read before a result is checked (RFC §21.2).

The rule (RK-21.2-062), which roomkit-rs keeps with its own engine:

- the dialect is the one whose URI ``$schema`` names exactly (an empty
  fragment allowed), Draft 4 to 2020-12; none, or any other URI, reads as
  2020-12, with a warning; Draft 3 is not read: a schema naming it, at its root
  or in a subschema, or writing a reference to its meta-schema, as written or
  resolved against the resource writing it, is invalid;
- formats are not checked, neither in the result nor in the schema;
- a pattern is an ECMA-262 regular expression with the u flag, read by
  ``regress`` within the engine's limits
  (:mod:`~roomkit.tools._mcp_ecma_regex`): one ECMA-262 refuses, or past
  them, invalidates the schema as it is read, wherever the dialect applies
  a subschema to a result;
- references resolve within the schema and the meta-schemas of the dialects
  read, nothing fetched, and land where the specification says
  (:mod:`~roomkit.tools._mcp_check_landing`). One with a
  fragment (a JSON pointer, an anchor) that names nothing, in the schema or in
  a document not held, invalidates the schema whether a result reaches it or
  not, wherever the dialect applies a subschema to a result: from the root and
  through what the references reach, a document the schema embeds included;
  not a definition no such reference reaches, a ``then`` or ``else`` without
  ``if``, the siblings of a ``$ref`` before 2019-09, ``contentSchema``, an
  example or an annotation; so does one reaching a value that is no schema
  there. A reference that is no URI reference, or an identifier or a
  reference its base cannot resolve (a relative one under a URN), invalidates
  the schema wherever a subschema writes it. One naming a whole document not
  held fails only where a result reaches it;
- an identifier or an anchor declares something only where the dialect
  writes subschemas: an identifier written elsewhere, in a subschema a
  reference's JSON pointer reaches or one that subschema applies,
  or one anchor name two subschemas of one resource declare, invalidates
  the schema
  (:mod:`~roomkit.tools._mcp_schema_declarations`);
- a schema whose gatherings of what was evaluated would cost past a bound
  is refused as it is read (:mod:`~roomkit.tools._mcp_schema_cost`); a
  result whose check runs past its budget fails, the check stopped there
  (:mod:`~roomkit.tools._mcp_check_budget`).

A provider reads each tool's schema once per listing (:func:`read_schema`),
then checks each result against that reading. ``jsonschema``,
``referencing`` and ``regress`` come with the ``mcp`` extra: imported where
they are used.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from typing import Any

from roomkit.tools._mcp_check_landing import Landing, entered, lands
from roomkit.tools._mcp_check_verdicts import gathers
from roomkit.tools._mcp_counted_validator import counted
from roomkit.tools._mcp_ecma_regex import InvalidPatternError, ecma_262
from roomkit.tools._mcp_schema_cost import too_costly_to_read
from roomkit.tools._mcp_schema_declarations import (
    crawled,
    declared_twice,
    outside_subschemas,
)
from roomkit.tools._mcp_schema_uri import (
    identified,
    is_uri_reference,
    resolved,
    resolver,
    resolves,
)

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

_SHOWN = 256
"""How much of a reference, or of a dialect, a message or a warning shows."""


class _UnreadError(Exception):
    """Why a schema is invalid, in a message that names what made it so."""


@dataclass(frozen=True, slots=True)
class _Reference:
    """A reference the walk follows where it meets it, as *keyword* lands it
    (:func:`~roomkit.tools._mcp_check_landing.lands`)."""

    keyword: str
    written: str


@dataclass(frozen=True, slots=True)
class SchemaReading:
    """An output schema as read: the validator a result is checked with, and
    whether it gathers what was evaluated; or why the schema is invalid
    (``Invalid schema for tool …``)."""

    validator: Any = None
    invalid: str | None = None
    gathers: bool = False


def read_schema(name: str, schema: Any) -> SchemaReading:
    """Read *schema*, the output schema tool *name* was listed with."""
    from jsonschema import SchemaError

    try:
        validator, specification = _dialect(name, schema)
        validator.check_schema(schema, format_checker=None)
        with _failures_as_unread():
            held = _check_references(schema, specification)
            too_costly = too_costly_to_read(specification, held.resolver, schema)
        if too_costly is not None:
            return SchemaReading(invalid=too_costly)
        # The resolver of the root in the registry crawled once: built from
        # the registry, jsonschema would crawl the root again at each anchor
        # a dynamic reference misses.
        checking = counted(validator)(schema, registry=held.registry, _resolver=held.resolver)
        return SchemaReading(validator=checking, gathers=gathers(schema))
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


@dataclass(frozen=True, slots=True)
class _Registered:
    """The registry a schema is crawled into once, and the resolver of its
    root there, with the meta-schemas held beside it."""

    registry: Any
    resolver: Any


def _check_references(schema: Any, specification: Any) -> _Registered:
    """Check what every subschema writes, then resolve the references where
    *schema* is applied to a result: where it is registered, for its cost to
    be read and a result checked."""
    keywords = _REFERENCES[specification.name]
    for written_in, subschema in _subschemas(specification, schema):
        _check_written(specification, written_in, subschema, keywords)
    twice = declared_twice(specification, schema)
    if twice is not None:
        raise _UnreadError(f"an anchor is declared twice in one resource ({twice[:_SHOWN]!r})")
    held = _registered(specification, schema)
    outside = outside_subschemas(specification, schema)
    _resolve_applied(specification, keywords, held.resolver, schema, outside)
    return held


@contextlib.contextmanager
def _failures_as_unread() -> Generator[None]:
    """What reading raises on a part no dialect checked, an identifier that
    is no string in a subschema of another dialect, as a schema invalid."""
    try:
        yield
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        raise _UnreadError(f"a reference cannot be read ({type(error).__name__})") from error


def _registered(specification: Any, schema: Any) -> _Registered:
    """*schema* crawled once, anchors found then, not at each lookup."""
    from jsonschema_specifications import REGISTRY

    base = _joined(specification, "", schema)
    own = crawled(specification, base, schema)
    return _Registered(own, resolver(REGISTRY.combine(own), base))


def _check_written(
    specification: Any, base: str, subschema: dict[str, Any], keywords: tuple[str, ...]
) -> None:
    """Refuse what a subschema written in the resource at *base* writes that
    no reading accepts: Draft 3 named, a reference that is no URI reference,
    one to Draft 3's meta-schema as written or resolved, an identifier or a
    reference its base cannot resolve."""
    dialect = subschema.get("$schema")
    if isinstance(dialect, str) and dialect.removesuffix("#") == _DRAFT_3:
        raise _UnreadError(f"JSON Schema Draft 3 is not read ({dialect[:_SHOWN]!r})")
    identifier = specification.create_resource(subschema).id()
    if isinstance(identifier, str):
        _check_resolvable(identifier, base)
    uri = _joined(specification, base, subschema)
    for keyword in keywords:
        reference = subschema.get(keyword)
        if not isinstance(reference, str):
            continue
        _check_resolvable(reference, uri)
        document = resolved(uri, reference).partition("#")[0]
        if document == _DRAFT_3:
            raise _UnreadError(f"JSON Schema Draft 3 is not read ({document[:_SHOWN]!r})")


def _check_resolvable(reference: str, base: str) -> None:
    """Refuse *reference*, an identifier or a reference written in the
    resource at *base*, where it is no URI reference or where *base*
    resolves none of it (:func:`~roomkit.tools._mcp_schema_uri.resolves`),
    as RFC 3986 reads both."""
    if not is_uri_reference(reference):
        raise _UnreadError(f"a reference is no URI reference ({reference[:_SHOWN]!r})")
    if not resolves(base, reference):
        raise _UnreadError(
            f"a URI reference cannot be resolved against its base ({reference[:_SHOWN]!r})"
        )


def _joined(specification: Any, base: str, subschema: dict[str, Any]) -> str:
    """The URI of the resource *subschema*, written in the one at *base*,
    is in: its own where it writes an identifier."""
    identifier = specification.create_resource(subschema).id()
    return identified(base, identifier) if isinstance(identifier, str) else base


def _resolve_applied(
    specification: Any,
    keywords: tuple[str, ...],
    resolver: Any,
    schema: Any,
    outside: set[int],
) -> None:
    """Walk the subschemas the dialect applies, from the root and through the
    references, resolving each reference met; read a place *outside* the
    subschemas a reference reaches as a subschema written there, and refuse
    one that writes an identifier, reached by the reference *via*. The walk
    meets what each subschema writes in the order it is written, so of
    several faults it names the first, whatever the interpreter's hash
    seed."""
    pending: list[tuple[Any, Any, Any, str]] = [(resolver, specification, schema, "")]
    read: set[int] = set()
    while pending:
        resolver, dialect, contents, via = pending.pop()
        if isinstance(contents, _Reference):
            reached = _reach(resolver, contents)
            if reached is None:
                continue
            if not isinstance(reached.contents, dict | bool):
                raise _UnreadError(f"a reference names no schema ({contents.written[:_SHOWN]!r})")
            pending.append((reached.resolver, dialect, reached.contents, contents.written))
            continue
        if not isinstance(contents, dict) or id(contents) in read:
            continue
        read.add(id(contents))
        if id(contents) in outside:
            # A place no subschema is written, which a reference applies:
            # read as one.
            _check_written(specification, resolver._base_uri, contents, keywords)
        dialect = dialect.detect(contents)
        if id(contents) in outside and isinstance(dialect.create_resource(contents).id(), str):
            raise _UnreadError(
                f"a reference reaches an identifier outside the subschemas ({via[:_SHOWN]!r})"
            )
        _check_patterns(specification, contents)
        met = [
            (resolver, dialect, each, via)
            if isinstance(each, _Reference)
            else (entered(resolver, each), dialect, each.contents, via)
            for each in _applied(specification, keywords, contents)
        ]
        # The first written is met first.
        pending.extend(reversed(met))


def _check_patterns(specification: Any, contents: dict[str, Any]) -> None:
    """Refuse a pattern *contents* applies that ECMA-262 does not read: its
    ``pattern``, and the names of its ``patternProperties``."""
    if specification.name in _REF_ALONE and "$ref" in contents:
        # Its siblings are not read in these dialects.
        return
    written = [contents["pattern"]] if "pattern" in contents else []
    named = contents.get("patternProperties")
    if isinstance(named, dict):
        written.extend(named)
    for pattern in written:
        try:
            ecma_262(pattern)
        except InvalidPatternError as error:
            raise _UnreadError(unread_pattern(error)) from error


def unread_pattern(error: InvalidPatternError) -> str:
    """Why a schema applying the pattern *error* names is invalid."""
    if not isinstance(error.pattern, str):
        return error.why
    return f"{error.why} ({error.pattern[:_SHOWN]!r})"


def _reach(resolver: Any, reference: _Reference) -> Landing | None:
    """Where *reference* lands, or ``None`` for a whole document not held,
    which only a result that reaches it fails."""
    from referencing.exceptions import Unresolvable

    written = reference.written
    try:
        return lands(resolver, reference.keyword, written)
    except Unresolvable as error:
        if written.partition("#")[2]:
            raise _UnreadError(f"a reference names nothing ({written[:_SHOWN]!r})") from error
        # A whole document the host does not hold.
        return None


def _applied(
    specification: Any, keywords: tuple[str, ...], contents: dict[str, Any]
) -> Iterator[Any]:
    """The references *contents* writes, and the subschemas its dialect
    applies to a result, in the order they are written."""
    alone = specification.name in _REF_ALONE and "$ref" in contents
    for key, value in contents.items():
        if key in keywords:
            if isinstance(value, str):
                yield from _references(key, value)
        elif not alone:
            # Its siblings are not read in these dialects.
            yield from _applied_at(specification, contents, key, value)


def _references(keyword: str, written: str) -> Iterator[_Reference]:
    """What the reference *written* at *keyword* reaches. A dynamic one
    reaches where it lands, and what it names only where an engine compiles
    that too: a ``$dynamicRef`` naming a document, a 2019-09
    ``$recursiveRef`` other than ``#``, with its resource's root, read in its
    place."""
    if keyword == "$recursiveRef":
        if written not in ("", "#"):
            yield _Reference("$ref", written)
            yield _Reference("$ref", "#")
        yield _Reference(keyword, "#")
        return
    if keyword == "$dynamicRef" and written and not written.startswith("#"):
        yield _Reference("$ref", written)
    yield _Reference(keyword, written)


def _applied_at(
    specification: Any, contents: dict[str, Any], key: str, value: Any
) -> Iterator[Any]:
    """The subschemas the member *key* of *contents* applies to a result."""
    if key in _DEFINITIONS or key in _NOT_APPLIED:
        return
    if key in ("then", "else") and "if" not in contents:
        return
    if key == "additionalItems" and not isinstance(contents.get("items"), list):
        # Applied beside an array of items alone; no keyword of 2020-12.
        return
    if key == "dependencies":
        if specification.name in _REF_ALONE and isinstance(value, dict):
            # A schema dependency, whatever the kind of the dependencies before it.
            for each in value.values():
                if isinstance(each, dict):
                    yield specification.create_resource(each)
        return
    for subresource in specification.create_resource({key: value}).subresources():
        if isinstance(subresource.contents, dict):
            yield subresource


def _subschemas(specification: Any, schema: Any) -> Iterator[tuple[str, dict[str, Any]]]:
    """Every subschema *schema* writes, definitions and unapplied ones
    included, ``dependencies`` read whatever the kind of its first value,
    in the order they are written: with the URI of the resource it is
    written in."""
    pending: list[tuple[str, Any]] = [("", schema)]
    while pending:
        base, contents = pending.pop()
        if not isinstance(contents, dict):
            continue
        yield base, contents
        uri = _joined(specification, base, contents)
        pending.extend((uri, each) for each in reversed(list(_written(specification, contents))))


def _written(specification: Any, contents: dict[str, Any]) -> Iterator[Any]:
    """The subschemas *contents* writes, in the order they are written."""
    for key, value in contents.items():
        if key == "dependencies":
            if isinstance(value, dict):
                yield from value.values()
            continue
        for subresource in specification.create_resource({key: value}).subresources():
            yield subresource.contents
