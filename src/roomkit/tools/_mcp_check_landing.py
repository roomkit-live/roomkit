"""Where a reference lands, as an MCP tool's output schema is read and as a
result is checked against it (RFC §21.2, RK-21.2-062).

``referencing`` finds what a reference names. What it applies, and where that
resolves its own references, is written here, as the specification says and
as roomkit-rs's engine does:

- a ``$ref`` applies what it names, a ``$dynamicAnchor`` as a plain anchor:
  ``referencing`` looks one up through the dynamic scope whatever keyword
  names it;
- a ``$dynamicRef`` naming a ``$dynamicAnchor`` applies the subschema the
  outermost resource of the dynamic scope declares it on, whose own
  references resolve in that resource: ``referencing`` leaves them in the one
  writing the ``$dynamicRef``;
- a 2019-09 ``$recursiveRef`` applies its resource's root or, where that root
  declares ``$recursiveAnchor: true``, the outermost resource of the dynamic
  scope declaring it too, past the resources that do not (2019-09
  §8.2.4.2.2): ``referencing`` stops at the first that does not.

The dynamic scope holds every resource the check came through: one a
reference leaves, and one a subschema with its own identifier is embedded in
(:func:`entered`), which ``jsonschema`` leaves out.
``referencing`` comes with the ``mcp`` extra: imported where it is used.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple
from urllib.parse import urldefrag

type Keyword = Callable[[Any, Any, Any, dict[str, Any]], Any]

_STARTS_A_RESOURCE = ("$id", "id")
"""What a subschema names its own resource with, ``id`` in draft 4."""


class Landing(NamedTuple):
    """What a reference applies, and the resolver of its own references."""

    contents: Any
    resolver: Any


def lands(resolver: Any, keyword: str, reference: Any) -> Landing:
    """Where *reference*, which a subschema resolving with *resolver* writes
    at *keyword*, lands."""
    return _LANDINGS[keyword](resolver, reference)


def entered(resolver: Any, resource: Any) -> Any:
    """The resolver of *resource*, a subschema applied where *resolver*
    resolves: where it declares its own identifier, the resource around it
    joins the dynamic scope."""
    inner = resolver.in_subresource(resource)
    return resolver if inner is resolver else _moved(resolver, inner._base_uri)


def applied_resolver(validator: Any, schema: Any) -> Any:
    """The resolver of *schema*, a subschema *validator* applies."""
    if not isinstance(schema, dict) or not any(name in schema for name in _STARTS_A_RESOURCE):
        return validator._resolver
    resource = _specification(type(validator)).create_resource(schema)
    return entered(validator._resolver, resource)


@functools.cache
def _specification(validator: Any) -> Any:
    """The dialect of *validator*, a ``jsonschema`` validator class, as
    ``referencing`` knows it."""
    from referencing.jsonschema import specification_with

    return specification_with(validator.ID_OF(validator.META_SCHEMA))


def reference_keywords(validator: Any) -> dict[str, Keyword]:
    """The keywords that reference a schema, as a check applies them, where
    *validator*, a ``jsonschema`` validator class, reads them."""
    return {name: keyword for name, keyword in _APPLIED.items() if name in validator.VALIDATORS}


def _applying(keyword: str) -> Keyword:
    def applied(
        validator: Any, reference: Any, instance: Any, schema: dict[str, Any]
    ) -> Iterator[Any]:
        contents, resolver = lands(validator._resolver, keyword, reference)
        return validator.descend(instance, contents, resolver=resolver)

    return applied


def _ref(resolver: Any, reference: Any) -> Landing:
    name = _anchor_name(reference)
    if name is None:
        named = resolver.lookup(reference)
        return Landing(named.contents, _moved(resolver, named.resolver._base_uri))
    document, anchor = _declared(resolver, reference, name)
    return Landing(anchor.resource.contents, _moved(resolver, document))


def _dynamic_ref(resolver: Any, reference: Any) -> Landing:
    from referencing.jsonschema import DynamicAnchor

    name = _anchor_name(reference)
    if name is None:
        return _ref(resolver, reference)
    landed, anchor = _declared(resolver, reference, name)
    if isinstance(anchor, DynamicAnchor):
        # Innermost first: the last declaring it is the outermost. A root
        # without an identifier is in no dynamic scope, its own neither.
        own = [resolver._base_uri] if resolver._base_uri else []
        for uri in (*own, *(uri for uri, _ in resolver.dynamic_scope())):
            each = _anchor_of(resolver, uri, name)
            if isinstance(each, DynamicAnchor):
                landed, anchor = uri, each
    return Landing(anchor.resource.contents, _moved(resolver, landed))


def _recursive_ref(resolver: Any, reference: Any) -> Landing:
    """``#`` is the only value 2019-09 defines: any other is read as it."""
    landed, contents = resolver._base_uri, resolver.lookup("#").contents
    if _recursive(contents):
        for uri, _ in resolver.dynamic_scope():
            # Each is held at the URI the scope names it by. Looked up as a
            # reference, a root's relative one would be joined to the base of
            # the resource writing the $recursiveRef, and name another resource.
            each = resolver._evolve(base_uri=uri).lookup("#").contents
            if _recursive(each):
                landed, contents = uri, each
    return Landing(contents, _moved(resolver, landed))


_LANDINGS: dict[str, Callable[[Any, Any], Landing]] = {
    "$ref": _ref,
    "$dynamicRef": _dynamic_ref,
    "$recursiveRef": _recursive_ref,
}

_APPLIED: dict[str, Keyword] = {keyword: _applying(keyword) for keyword in _LANDINGS}


def _moved(resolver: Any, base: str) -> Any:
    """*resolver*, moved to the resource at *base*: the one it leaves joins
    the dynamic scope."""
    return resolver._evolve(base_uri=base)


def _anchor_name(reference: Any) -> str | None:
    """The anchor *reference* names, or ``None`` where it names a whole
    document or a place in one by its JSON pointer."""
    if not isinstance(reference, str):
        # No reference: referencing fails on it, as on any schema it cannot read.
        return None
    fragment = urldefrag(reference).fragment
    return fragment if fragment and not fragment.startswith("/") else None


def _declared(resolver: Any, reference: str, name: str) -> tuple[str, Any]:
    """The document *reference* names, by its URI, and the anchor *name* it
    declares."""
    document = resolver.lookup(urldefrag(reference).url or "#").resolver
    return document._base_uri, document._registry.anchor(document._base_uri, name).value


def _anchor_of(resolver: Any, uri: str, name: str) -> Any:
    """The anchor *name* of the resource at *uri*, if it declares one."""
    from referencing.exceptions import NoSuchAnchor

    try:
        return resolver._registry.anchor(uri, name).value
    except NoSuchAnchor:
        return None


def _recursive(contents: Any) -> bool:
    return isinstance(contents, dict) and contents.get("$recursiveAnchor") is True
