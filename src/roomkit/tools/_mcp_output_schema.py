"""How an MCP tool's output schema is read before a result is checked (RFC §21.2).

Read alike by roomkit and roomkit-rs (RK-21.2-062):

- in the dialect its ``$schema`` names, Draft 4 to 2020-12; none names
  2020-12; one unknown is read as 2020-12, with a warning; Draft 3 is not read,
  the schema invalid, nor is its meta-schema reached by a reference;
- its references (``$ref``, ``$dynamicRef``) resolve within the schema and the
  meta-schemas of those dialects, nothing fetched. One with a fragment (a JSON
  pointer, an anchor) that names nothing, in the schema or in a document not
  held, invalidates the schema whether a result reaches it or not, wherever
  the dialect applies a subschema to a result: from the root and through what
  the references reach, a whole document the schema holds included; not a
  definition no such reference reaches, a ``then`` or ``else`` without ``if``,
  the siblings of a ``$ref`` before 2019-09, ``contentSchema``, an example or
  an annotation. One naming a whole document not held fails only where a
  result reaches it. A reference that is no URI reference invalidates the
  schema wherever it is written in a subschema.

A schema is read once per tool and schema, not at each call. ``jsonschema``
and ``referencing`` come with the ``mcp`` extra: imported where they are used.
"""

from __future__ import annotations

import functools
import json
import logging
import re
from collections.abc import Iterator
from typing import Any
from urllib.parse import urlsplit

logger = logging.getLogger("roomkit.tools.mcp")

_DRAFT_3_META_SCHEMA = "http://json-schema.org/draft-03/schema"

_DIALECTS = {
    "http://json-schema.org/draft-04/schema": "Draft4Validator",
    "http://json-schema.org/draft-06/schema": "Draft6Validator",
    "http://json-schema.org/draft-07/schema": "Draft7Validator",
    "https://json-schema.org/draft/2019-09/schema": "Draft201909Validator",
    "https://json-schema.org/draft/2020-12/schema": "Draft202012Validator",
}
"""The dialects read, by the URI ``$schema`` names them with (an empty
fragment, ``#``, allowed), and the validator of each; any other is unknown."""

_BEFORE_2019 = frozenset({"draft-04", "draft-06", "draft-07"})
"""Where a ``$ref`` makes its siblings unread, and ``dependencies`` is a keyword."""

_DEFINITIONS = ("$defs", "definitions")
_NOT_APPLIED = ("contentSchema",)

_URI_REFERENCE = re.compile(r"(?:[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=]|%[0-9A-Fa-f]{2})*")
"""The characters RFC 3986 lets a URI reference hold, percent escapes whole."""

_SHOWN = 256
"""How much of a reference, or of a dialect, a message or a warning shows."""

_CACHED_READINGS = 512


class _UnreadError(Exception):
    """Why a schema is invalid, in a message that names what made it so."""


def schema_validator(name: str, schema: dict[str, Any]) -> Any:
    """The ``jsonschema`` validator class that reads *schema*, the output
    schema tool *name* was listed with.

    Raises:
        RuntimeError: the schema is invalid, ``Invalid schema for tool …``.
    """
    try:
        text = json.dumps(schema, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"Invalid schema for tool {name}: {error}") from error
    validator, why = _reading(name, text)
    if why is not None:
        raise RuntimeError(f"Invalid schema for tool {name}: {why}")
    return validator


@functools.lru_cache(maxsize=_CACHED_READINGS)
def _reading(name: str, text: str) -> tuple[Any, str | None]:
    """The validator reading the schema written *text*, or why it is invalid."""
    from jsonschema import SchemaError

    schema = json.loads(text)
    try:
        validator = _dialect(name, schema)
        validator.check_schema(schema)
        _check_references(schema, validator)
    except SchemaError as error:
        return None, error.message[:_SHOWN]
    except _UnreadError as error:
        return None, str(error)
    return validator, None


def _dialect(name: str, schema: Any) -> Any:
    import jsonschema

    dialect = schema.get("$schema") if isinstance(schema, dict) else None
    if not isinstance(dialect, str):
        return jsonschema.Draft202012Validator
    uri = dialect.removesuffix("#")
    if uri == _DRAFT_3_META_SCHEMA:
        raise _UnreadError(f"JSON Schema Draft 3 is not read ({dialect!r})")
    validator = _DIALECTS.get(uri)
    if validator is None:
        logger.warning(
            "MCP tool %r: its output schema names an unknown dialect (%r); read as 2020-12",
            name,
            dialect[:_SHOWN],
        )
        return jsonschema.Draft202012Validator
    return getattr(jsonschema, validator)


def _check_references(schema: Any, validator: Any) -> None:
    """Resolve the references where *schema* is applied to a result, and
    check every reference it writes is a URI reference."""
    from jsonschema_specifications import REGISTRY
    from referencing.exceptions import Unresolvable
    from referencing.jsonschema import DRAFT202012, specification_with

    specification = specification_with(validator.META_SCHEMA["$schema"], default=DRAFT202012)
    for reference in _written_references(specification, schema):
        _check_syntax(reference)
    resource = specification.create_resource(schema)
    base = resource.id() or ""
    registry = REGISTRY.with_resource(base, resource)
    try:
        if _has_anchor_reference(specification, schema):
            # An anchor is found by crawling: once, not at each lookup.
            registry = registry.crawl()
        _resolve_applied(specification, registry.resolver(base_uri=base), schema)
    except Unresolvable as error:
        raise _UnreadError(f"a reference names nothing ({_shown(error)})") from error
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        raise _UnreadError(f"a reference cannot be read ({type(error).__name__})") from error


def _resolve_applied(specification: Any, resolver: Any, schema: Any) -> None:
    """Walk the subschemas the dialect applies, from the root and through the
    references, resolving each reference met."""
    pending: list[tuple[Any, Any]] = [(resolver, schema)]
    read: set[int] = set()
    draft_3 = _draft_3_objects()
    while pending:
        resolver, contents = pending.pop()
        if not isinstance(contents, dict) or id(contents) in read:
            continue
        read.add(id(contents))
        for keyword in ("$ref", "$dynamicRef"):
            reference = contents.get(keyword)
            if isinstance(reference, str):
                reached = _reach(resolver, reference, draft_3)
                if reached is not None:
                    pending.append((reached.resolver, reached.contents))
        if specification.name in _BEFORE_2019 and "$ref" in contents:
            # Its siblings are not read in these dialects.
            continue
        for subresource in _applied_subresources(specification, contents):
            pending.append((resolver.in_subresource(subresource), subresource.contents))


def _reach(resolver: Any, reference: str, draft_3: frozenset[int]) -> Any:
    """What *reference* reaches, or ``None`` for a whole document not held,
    which only a result that reaches it fails."""
    from referencing.exceptions import Unresolvable

    if reference.partition("#")[2]:
        reached = resolver.lookup(reference)
    else:
        try:
            reached = resolver.lookup(reference)
        except Unresolvable:
            # A whole document the host does not hold.
            return None
    if id(reached.contents) in draft_3:
        raise _UnreadError(f"JSON Schema Draft 3 is not read ({reference[:_SHOWN]!r})")
    return reached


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
    if specification.name in _BEFORE_2019 and isinstance(dependencies, dict):
        # A schema dependency, whatever the kind of the dependencies before it.
        for value in dependencies.values():
            if isinstance(value, dict):
                yield specification.create_resource(value)


def _written_references(specification: Any, schema: Any) -> Iterator[str]:
    """Every reference written in a subschema of *schema*, definitions and
    unapplied subschemas included."""
    pending = [schema]
    while pending:
        contents = pending.pop()
        if not isinstance(contents, dict):
            continue
        for keyword in ("$ref", "$dynamicRef"):
            reference = contents.get(keyword)
            if isinstance(reference, str):
                yield reference
        pending.extend(_subschemas(specification, contents))


def _subschemas(specification: Any, contents: dict[str, Any]) -> list[Any]:
    """Every subschema *contents* writes, ``dependencies`` read whatever the
    kind of its first value."""
    written = {key: value for key, value in contents.items() if key != "dependencies"}
    found = [sub.contents for sub in specification.create_resource(written).subresources()]
    dependencies = contents.get("dependencies")
    if isinstance(dependencies, dict):
        found.extend(value for value in dependencies.values() if isinstance(value, dict))
    return found


def _has_anchor_reference(specification: Any, schema: Any) -> bool:
    return any(
        (fragment := reference.partition("#")[2]) and not fragment.startswith("/")
        for reference in _written_references(specification, schema)
    )


def _check_syntax(reference: str) -> None:
    if _URI_REFERENCE.fullmatch(reference) is None or reference.count("#") > 1:
        raise _UnreadError(f"a reference is no URI reference ({reference[:_SHOWN]!r})")
    try:
        urlsplit(reference)
    except ValueError as error:
        raise _UnreadError(f"a reference is no URI reference ({reference[:_SHOWN]!r})") from error


@functools.cache
def _draft_3_objects() -> frozenset[int]:
    """The objects of the Draft 3 meta-schema, which a reference may not reach."""
    from jsonschema_specifications import REGISTRY

    found: set[int] = set()
    pending: list[Any] = [REGISTRY.contents(_DRAFT_3_META_SCHEMA)]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            found.add(id(value))
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    return frozenset(found)


def _shown(error: Exception) -> str:
    """The reference an ``Unresolvable`` names, without the document it was
    looked up in."""
    reference = getattr(error, "ref", None)
    if isinstance(reference, str):
        return repr(reference[:_SHOWN])
    return type(error).__name__
