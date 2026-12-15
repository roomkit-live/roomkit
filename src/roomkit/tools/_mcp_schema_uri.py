"""How an MCP tool's output schema reads the URIs it writes: as RFC 3986
does (RK-21.2-062, RMK-2327).

roomkit-rs's engine reads each identifier and reference as an RFC 3986 URI
reference, resolves it by RFC 3986's algorithm (section 5.2) whatever its
scheme, and names a resource by its URI normalized (section 6.2.2).
``urllib.parse`` does none of it: it accepts what the grammar refuses
(``#/$defs/A[B]``, ``a b``), resolves only the schemes it lists, keeps a dot
segment under an empty base, and reads ``http:x`` under an http base as
relative. So reading a schema, and resolving its references
(:mod:`~roomkit.tools._mcp_check_landing`), use these instead.

A schema whose root names no absolute URI is resolved under
``json-schema:///``, as roomkit-rs's engine does, and its URIs are kept
relative to it: the root's own is ``""``, a definition declaring ``x`` is
``x``. ``referencing`` comes with the ``mcp`` extra: imported where it is
used.
"""

from __future__ import annotations

import functools
import ipaddress
import re
from dataclasses import dataclass
from typing import Any

_UNRESERVED = r"A-Za-z0-9\-._~"
_SUB_DELIMS = r"!$&'()*+,;="
_ESCAPE = r"%[0-9A-Fa-f]{2}"
_PCHAR = rf"(?:[{_UNRESERVED}{_SUB_DELIMS}:@]|{_ESCAPE})"
_SEGMENTS = rf"(?:/{_PCHAR}*)*"
_AUTHORITY = (
    rf"(?:(?:[{_UNRESERVED}{_SUB_DELIMS}:]|{_ESCAPE})*@)?"
    rf"(?:\[[{_UNRESERVED}{_SUB_DELIMS}:]*\]|(?:[{_UNRESERVED}{_SUB_DELIMS}]|{_ESCAPE})*)(?::[0-9]*)?"
)
_NO_COLON = rf"(?:[{_UNRESERVED}{_SUB_DELIMS}@]|{_ESCAPE})+"
_QUERY = rf"(?:{_PCHAR}|[/?])*"
_GRAMMAR = re.compile(
    rf"(?:[A-Za-z][A-Za-z0-9+\-.]*:(?://{_AUTHORITY}{_SEGMENTS}|/(?:{_PCHAR}+{_SEGMENTS})?"
    rf"|{_PCHAR}+{_SEGMENTS}|)"
    rf"|//{_AUTHORITY}{_SEGMENTS}|/(?:{_PCHAR}+{_SEGMENTS})?|{_NO_COLON}{_SEGMENTS}|)"
    rf"(?:\?{_QUERY})?(?:#{_QUERY})?"
)
"""RFC 3986's ``URI-reference``, an IP literal's contents read apart
(:func:`_literal_valid`)."""

_PARTS = re.compile(r"(?:([^:/?#]+):)?(?://([^/?#]*))?([^?#]*)(?:\?([^#]*))?(?:#(.*))?", re.DOTALL)
"""RFC 3986's appendix B: a URI reference split into its five parts."""

_IP_FUTURE = re.compile(rf"[vV][0-9A-Fa-f]+\.[{_UNRESERVED}{_SUB_DELIMS}:]+")
_ESCAPED = re.compile(_ESCAPE)
_UNRESERVED_CHARACTER = re.compile(rf"[{_UNRESERVED}]")

DEFAULT_BASE = "json-schema:///"
"""The base a schema naming no absolute URI is resolved under."""


@dataclass(frozen=True, slots=True)
class _Parts:
    """A URI reference's five parts; ``None`` for one not written."""

    scheme: str | None
    authority: str | None
    path: str
    query: str | None
    fragment: str | None

    def __str__(self) -> str:
        scheme = "" if self.scheme is None else f"{self.scheme}:"
        authority = "" if self.authority is None else f"//{self.authority}"
        query = "" if self.query is None else f"?{self.query}"
        fragment = "" if self.fragment is None else f"#{self.fragment}"
        return f"{scheme}{authority}{self.path}{query}{fragment}"


def is_uri_reference(text: str) -> bool:
    """Whether *text* is a URI reference RFC 3986's grammar writes."""
    if _GRAMMAR.fullmatch(text) is None:
        return False
    authority = _split(text).authority
    host = "" if authority is None else authority.rpartition("@")[2]
    return not host.startswith("[") or _literal_valid(host[1 : host.index("]")])


def resolved(base: str, reference: str) -> str:
    """*reference* resolved against *base*, both URI references, by RFC 3986
    section 5.2, then normalized (section 6.2.2): relative to
    :data:`DEFAULT_BASE` where *base* names no scheme."""
    return _under_default_base(str(_normalized(_transform(_absolute(base), _split(reference)))))


def identified(base: str, identifier: str) -> str:
    """The URI of the resource declaring *identifier*, written in the one at
    *base*: *identifier* resolved, an empty fragment dropped."""
    return resolved(base, identifier).removesuffix("#")


def resolver(registry: Any, base_uri: str) -> Any:
    """A ``referencing`` resolver of *registry* at *base_uri*, which joins
    each reference and identifier to its base as :func:`resolved` does."""
    return _rfc_3986_resolver()(base_uri=base_uri, registry=registry)


@functools.cache
def _rfc_3986_resolver() -> Any:
    """A resolver as ``referencing``'s, which joins by RFC 3986: built where
    it is first used, ``referencing`` coming with the ``mcp`` extra.
    ``referencing`` refuses a subclass of its own, and jsonschema and
    ``referencing`` read a resolver by these members alone: its base, its
    registry, its dynamic scope (``previous``), ``lookup``,
    ``in_subresource``, ``dynamic_scope`` and ``_evolve``, each as
    ``referencing`` writes it but for the join. A JSON pointer walked in a
    lookup enters each resource it meets through ``in_subresource``."""
    import attrs
    from referencing import exceptions

    # What lookup returns: referencing exports it from no public module.
    from referencing._core import Resolved
    from rpds import List

    @attrs.frozen
    class Rfc3986Resolver:
        _base_uri: str = attrs.field(alias="base_uri")
        _registry: Any = attrs.field(alias="registry")
        _previous: Any = attrs.field(default=List(), repr=False, alias="previous")

        def lookup(self, ref: str) -> Any:
            if not isinstance(ref, str):
                # A reference no string fails as referencing fails on it.
                return self._registry.resolver(self._base_uri).lookup(ref)
            if ref.startswith("#"):
                uri, fragment = self._base_uri, ref[1:]
            else:
                uri, _, fragment = resolved(self._base_uri, ref).partition("#")
            try:
                retrieved = self._registry.get_or_retrieve(uri)
            except exceptions.NoSuchResource:
                raise exceptions.Unresolvable(ref=ref) from None
            except exceptions.Unretrievable as error:
                raise exceptions.Unresolvable(ref=ref) from error
            if fragment and not fragment.startswith("/"):
                anchored = retrieved.registry.anchor(uri, fragment)
                inner = self._evolve(registry=anchored.registry, base_uri=uri)
                return anchored.value.resolve(resolver=inner)
            inner = self._evolve(registry=retrieved.registry, base_uri=uri)
            if not fragment:
                # The whole document, as referencing's own lookup returns it:
                # before referencing 0.35.1, an empty pointer names nothing.
                return Resolved(contents=retrieved.value.contents, resolver=inner)
            return retrieved.value.pointer(pointer=fragment, resolver=inner)

        def in_subresource(self, subresource: Any) -> Any:
            identifier = subresource.id()
            if identifier is None:
                return self
            return attrs.evolve(self, base_uri=identified(self._base_uri, identifier))

        def dynamic_scope(self) -> Any:
            for uri in self._previous:
                yield uri, self._registry

        def _evolve(self, base_uri: str, **changes: Any) -> Any:
            previous = self._previous
            if self._base_uri and (not previous or base_uri != self._base_uri):
                previous = previous.push_front(self._base_uri)
            return attrs.evolve(self, base_uri=base_uri, previous=previous, **changes)

    return Rfc3986Resolver


def resolves(base: str, reference: str) -> bool:
    """Whether *base* resolves *reference*: a base with a scheme, no
    authority and a path that does not start with a slash (a URN, a
    ``mailto`` URI, ``http:x``) resolves only an empty reference, a fragment
    or one with a scheme of its own."""
    parts = _absolute(base)
    if parts.authority is not None or parts.path.startswith("/"):
        return True
    return not reference or reference.startswith("#") or _split(reference).scheme is not None


def _under_default_base(uri: str) -> str:
    """*uri* written relative to :data:`DEFAULT_BASE` where it is under it
    and so written reads back as itself: not where its path's first segment
    holds a colon (``a:b``, which would name a scheme) or its path starts
    with two slashes (which would name a host)."""
    if not uri.startswith(DEFAULT_BASE):
        return uri
    relative = uri[len(DEFAULT_BASE) :]
    if relative.startswith("/") or _split(relative).scheme is not None:
        return uri
    return relative


def _split(text: str) -> _Parts:
    match = _PARTS.fullmatch(text)
    # The pattern matches every string.
    assert match is not None  # nosec B101
    scheme, authority, path, query, fragment = match.groups()
    return _Parts(scheme, authority, path, query, fragment)


def _absolute(base: str) -> _Parts:
    """*base* with a scheme: resolved against :data:`DEFAULT_BASE` where it
    has none."""
    parts = _split(base)
    return parts if parts.scheme is not None else _transform(_split(DEFAULT_BASE), parts)


def _transform(base: _Parts, reference: _Parts) -> _Parts:
    """RFC 3986 section 5.2.2, strict: a reference with a scheme is absolute,
    whatever its base's."""
    if reference.scheme is not None:
        return _Parts(
            reference.scheme,
            reference.authority,
            _without_dots(reference.path),
            reference.query,
            reference.fragment,
        )
    if reference.authority is not None:
        path = _without_dots(reference.path)
        return _Parts(base.scheme, reference.authority, path, reference.query, reference.fragment)
    if not reference.path:
        query = base.query if reference.query is None else reference.query
        return _Parts(base.scheme, base.authority, base.path, query, reference.fragment)
    if reference.path.startswith("/"):
        path = _without_dots(reference.path)
    elif base.authority is not None and not base.path:
        path = _without_dots(f"/{reference.path}")
    else:
        path = _without_dots(base.path[: base.path.rfind("/") + 1] + reference.path)
    return _Parts(base.scheme, base.authority, path, reference.query, reference.fragment)


def _without_dots(path: str) -> str:
    """RFC 3986 section 5.2.4, its input buffer read from an index, so that
    a long path costs its length."""
    output: list[str] = []
    at, end = 0, len(path)
    while at < end:
        if path.startswith("../", at):
            at += 3
        elif path.startswith("./", at) or path.startswith("/./", at):
            at += 2
        elif path.startswith("/../", at):
            at += 3
            if output:
                output.pop()
        elif at + 2 == end and path.startswith("/.", at):
            output.append("/")
            at = end
        elif at + 3 == end and path.startswith("/..", at):
            if output:
                output.pop()
            output.append("/")
            at = end
        elif end - at <= 2 and path[at:] in (".", ".."):
            at = end
        else:
            stop = path.find("/", at + 1 if path[at] == "/" else at)
            stop = end if stop == -1 else stop
            output.append(path[at:stop])
            at = stop
    return "".join(output)


def _normalized(parts: _Parts) -> _Parts:
    """RFC 3986 section 6.2.2: the scheme and the host in lower case, a
    percent escape's hexadecimal digits in upper case, an unreserved
    character escaped written as itself."""
    return _Parts(
        None if parts.scheme is None else parts.scheme.lower(),
        None if parts.authority is None else _authority_normalized(parts.authority),
        _unescaped(parts.path),
        None if parts.query is None else _unescaped(parts.query),
        None if parts.fragment is None else _unescaped(parts.fragment),
    )


def _authority_normalized(authority: str) -> str:
    """*authority*, its host in lower case, its escapes normalized."""
    userinfo, at, host_port = authority.rpartition("@")
    if host_port.startswith("["):
        end = host_port.find("]") + 1
        host, port = host_port[:end], host_port[end:]
    else:
        host, colon, port = host_port.partition(":")
        port = colon + port
    host = _ESCAPED.sub(_upper, _unescaped(host).lower())
    return f"{_unescaped(userinfo)}{at}{host}{port}"


def _upper(escape: re.Match[str]) -> str:
    return escape.group().upper()


def _unescaped(text: str) -> str:
    """*text*, each percent escape of an unreserved character written as the
    character, the others in upper case."""

    def written(escape: re.Match[str]) -> str:
        character = chr(int(escape.group()[1:], 16))
        return character if _UNRESERVED_CHARACTER.fullmatch(character) else escape.group().upper()

    return _ESCAPED.sub(written, text)


def _literal_valid(literal: str) -> bool:
    """Whether *literal*, between an IP literal's brackets, is an IPv6
    address or an ``IPvFuture`` (RFC 3986 section 3.2.2), no zone named."""
    if _IP_FUTURE.fullmatch(literal):
        return True
    if "%" in literal:
        return False
    try:
        ipaddress.IPv6Address(literal)
    except ValueError:
        return False
    return True
