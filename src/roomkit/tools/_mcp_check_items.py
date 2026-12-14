"""``additionalItems`` as a counted check applies it
(:mod:`~roomkit.tools._mcp_counted_validator`): only beside an array of
``items``, as the dialects write it and roomkit-rs reads it (RK-21.2-062,
RMK-2327).

Beside ``items`` that is no array, ``additionalItems`` applies nothing. Its
subschema is read so too (:mod:`~roomkit.tools._mcp_output_schema`).
``jsonschema`` skips it beside an object, but measures a boolean ``items``, a
schema since Draft 6, as if it were an array, and fails on it: each result
holding an array then failed the call as an invalid schema.

``jsonschema`` comes with the ``mcp`` extra: imported where it is used.
"""

from __future__ import annotations

from typing import Any


def additional_items(validator: Any, additional: Any, instance: Any, schema: Any) -> Any:
    """``jsonschema``'s ``additionalItems`` beside an array of ``items``;
    nothing beside any other."""
    from jsonschema import _legacy_keywords

    if not validator.is_type(schema.get("items"), "array"):
        return
    yield from _legacy_keywords.additionalItems(validator, additional, instance, schema)
