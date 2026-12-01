"""How an MCP tool's output schema is read before a result is checked (RFC §21.2).

Read alike by roomkit and roomkit-rs:

- in the dialect its ``$schema`` names, Draft 4 to 2020-12; none names
  2020-12; one unknown is read as 2020-12, with a warning; Draft 3 is not read,
  the schema invalid;
- its references resolve within the schema and the dialects' meta-schemas,
  nothing fetched. One with a fragment (a JSON pointer, an anchor) that names
  nothing, in the schema or in a document not held, invalidates the schema as
  it is read, whether a result reaches it or not, wherever the schema is read
  against a result: its keywords and what its references reach, not a
  definition nothing references, an example or an annotation. One naming a
  whole document not held fails only where a result reaches it.

``jsonschema`` and ``referencing`` come with the ``mcp`` extra: imported where
they are used.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("roomkit.tools.mcp")

_DRAFT_3 = "draft-03"


def schema_validator(name: str, schema: dict[str, Any]) -> Any:
    """The ``jsonschema`` validator class that reads *schema*, the output
    schema tool *name* was listed with, once its references are checked.

    Raises:
        jsonschema.SchemaError: a Draft 3 schema.
        referencing.exceptions.Unresolvable: a reference whose fragment names
            nothing.
    """
    validator = _dialect(name, schema)
    _check_fragments(schema, validator)
    return validator


def _dialect(name: str, schema: dict[str, Any]) -> Any:
    from jsonschema import Draft202012Validator, SchemaError
    from jsonschema.validators import validator_for
    from referencing.jsonschema import specification_with

    dialect = schema.get("$schema")
    if not isinstance(dialect, str):
        return Draft202012Validator
    specification = specification_with(dialect, default=None)
    if specification is None:
        logger.warning(
            "MCP tool %r: its output schema names an unknown dialect (%s); read as 2020-12",
            name,
            dialect[:256],
        )
        return Draft202012Validator
    if specification.name == _DRAFT_3:
        raise SchemaError(f"JSON Schema Draft 3 is not read ({dialect})")
    return validator_for(schema)


# Where a schema holds definitions, read only where a reference reaches them.
_DEFINITIONS = ("$defs", "definitions")


def _check_fragments(schema: dict[str, Any], validator: Any) -> None:
    """Resolve every reference with a fragment where *schema* is read against
    a result: from its root, through its subschemas (not an example or an
    annotation), its definitions only where a reference reaches them."""
    from jsonschema_specifications import REGISTRY
    from referencing.jsonschema import DRAFT202012, specification_with

    specification = specification_with(validator.META_SCHEMA["$schema"], default=DRAFT202012)
    resource = specification.create_resource(schema)
    base = resource.id() or ""
    resolver = REGISTRY.with_resource(base, resource).resolver(base_uri=base)
    _resolve_fragments(specification, resolver, schema, set())


def _resolve_fragments(specification: Any, resolver: Any, contents: Any, read: set[int]) -> None:
    """Resolve the fragments of *contents*, a subschema read in
    *specification*'s dialect, then of what it reaches; *read* holds those
    already read, as references may loop."""
    if not isinstance(contents, dict) or id(contents) in read:
        return
    read.add(id(contents))
    reference = contents.get("$ref")
    if isinstance(reference, str) and reference.partition("#")[2]:
        # Raises Unresolvable when the fragment names nothing.
        reached = resolver.lookup(reference)
        _resolve_fragments(specification, reached.resolver, reached.contents, read)
    rest = {key: value for key, value in contents.items() if key not in _DEFINITIONS}
    for subresource in specification.create_resource(rest).subresources():
        inner = resolver.in_subresource(subresource)
        _resolve_fragments(specification, inner, subresource.contents, read)
