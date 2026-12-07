"""MCP as RoomKit reads it on the wire (RFC §21.2).

The MCP SDK's models keep only the fields they model and check the handshake
more strictly than RoomKit does. Where the RFC says a host keeps what the
server sent, RoomKit reads the raw result (:mod:`roomkit.tools._mcp_capture`)
by these rules and gives the SDK only a copy it can parse, as roomkit-rs does
(``roomkit-mcp``: ``raw.rs``, ``protocol.rs``, ``resources.rs``). The SDK
still carries the transports, the request ids, the deadlines and the
cancellations.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping
from typing import Any

from pydantic import (
    AnyUrl,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    model_validator,
)

RAW_RESULT: TypeAdapter[dict[str, Any]] = TypeAdapter(dict[str, Any])
"""A result read whole, as the server sent it."""

_URI: TypeAdapter[AnyUrl] = TypeAdapter(AnyUrl)

# An extension's identifier (SEP-2133), the grammar of a ``_meta`` key with its
# prefix required: dot-separated labels, each starting with a letter and ending
# with a letter or digit, then ``/`` and a name that starts and ends alphanumeric.
_LABEL = r"[A-Za-z](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
_NAME = r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
_EXTENSION_ID = re.compile(rf"{_LABEL}(?:\.{_LABEL})*/{_NAME}")


class _WithMeta(BaseModel):
    """What RoomKit checks of a host request's parameters and of its result:
    a ``_meta``, when there is one, is an object (RK-21.2-046). Every other
    member is the caller's, or the server's, own."""

    model_config = ConfigDict(extra="allow")

    meta: dict[str, Any] | None = Field(default=None, alias="_meta")


class _Content(BaseModel):
    """One content of a ``resources/read`` result: a URI, and a text or a blob."""

    model_config = ConfigDict(extra="allow")

    uri: str
    mime_type: str | None = Field(default=None, alias="mimeType")
    meta: dict[str, Any] | None = Field(default=None, alias="_meta")
    text: Any = None
    blob: Any = None

    @model_validator(mode="after")
    def _text_or_blob(self) -> _Content:
        # The model's union: a text or a blob; the other member, when present
        # too, is an ordinary extension of the content.
        if not isinstance(self.text, str) and not isinstance(self.blob, str):
            raise ValueError("a resource content carries a text or a blob")
        return self


class _Resource(BaseModel):
    model_config = ConfigDict(extra="allow")

    contents: list[_Content]
    meta: dict[str, Any] | None = Field(default=None, alias="_meta")


def host_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    """The parameters of a host request, as the caller wrote them.

    The SDK sends an empty set as no ``params`` member at all, and an empty
    or ``None`` ``_meta`` as none (RK-21.2-046).

    Raises:
        pydantic.ValidationError: Its ``_meta`` is not an object.
    """
    sent = dict(params or {})
    _WithMeta.model_validate(sent)
    return sent


def host_result(result: dict[str, Any]) -> dict[str, Any]:
    """A host request's result as the server sent it, but for its members
    sent as ``null``; nulls nested in a member are kept.

    Raises:
        pydantic.ValidationError: Its ``_meta`` is not an object.
    """
    _WithMeta.model_validate(result)
    return {name: value for name, value in result.items() if value is not None}


def resource_uri(uri: str) -> str:
    """*uri* as RoomKit sends it: parsed and normalized, the host lowercased
    and a space percent-encoded (``https://EXAMPLE.com/a b`` reads
    ``https://example.com/a%20b``).

    Raises:
        pydantic.ValidationError: *uri* is not an absolute URI.
    """
    return str(_URI.validate_python(uri))


def web_page(url: Any) -> str | None:
    """*url*, normalized as :func:`resource_uri` does, when it is an ``http``
    or ``https`` one; ``None`` for anything else a server writes there."""
    try:
        page = _URI.validate_python(url)
    except ValidationError:
        return None
    return str(page) if page.scheme in ("http", "https") and page.host else None


def resource_result(result: dict[str, Any]) -> dict[str, Any]:
    """A ``resources/read`` result as the server sent it, extension fields and
    explicit nulls kept, once its shape is checked: contents that each carry
    a URI and a text or a blob. Each content's URI is normalized as
    :func:`resource_uri` does.

    Raises:
        pydantic.ValidationError: The result is not a resource read's.
    """
    parsed = _Resource.model_validate(result)
    for raw, content in zip(result["contents"], parsed.contents, strict=True):
        raw["uri"] = resource_uri(content.uri)
    return result


def compatible_handshake(result: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of an ``initialize`` or ``server/discover`` result that the
    SDK's model accepts where
    RoomKit's reading is laxer: extension settings that are not objects, and
    a ``serverInfo`` ``description`` or icon ``theme`` of any shape, are left
    out of it. The result itself is kept whole."""
    parsable = copy.deepcopy(dict(result))
    capabilities = parsable.get("capabilities")
    if isinstance(capabilities, dict):
        extensions = capabilities.get("extensions")
        if isinstance(extensions, dict):
            capabilities["extensions"] = {
                name: settings
                for name, settings in extensions.items()
                if isinstance(settings, dict)
            }
        else:
            capabilities.pop("extensions", None)
    info = parsable.get("serverInfo")
    if isinstance(info, dict):
        info.pop("description", None)
        icons = info.get("icons")
        if isinstance(icons, list):
            for icon in icons:
                if isinstance(icon, dict):
                    icon.pop("theme", None)
    return parsable


SERVER_INFO_META_KEY = "io.modelcontextprotocol/serverInfo"
"""Where a ``server/discover`` result (MCP 2026-07-28) says what the server
is: its ``_meta``, where an ``initialize`` result has a ``serverInfo``."""


def server_info(handshake: Mapping[str, Any]) -> dict[str, Any]:
    """What the server said of itself in its handshake or its discovery
    result, as it sent it, but for the members it sent as ``null`` (in it and
    in each of its icons)."""
    if "supportedVersions" in handshake:
        # A discovery result: what it says of the server is in its _meta.
        meta = handshake.get("_meta")
        info = meta.get(SERVER_INFO_META_KEY) if isinstance(meta, dict) else None
    else:
        info = handshake.get("serverInfo")
    if not isinstance(info, dict):
        return {}
    kept = {name: copy.deepcopy(value) for name, value in info.items() if value is not None}
    icons = kept.get("icons")
    if isinstance(icons, list):
        kept["icons"] = [
            {name: value for name, value in icon.items() if value is not None}
            if isinstance(icon, dict)
            else icon
            for icon in icons
        ]
    return kept


def server_extensions(handshake: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The extensions the server declared in its handshake whose settings are
    an object, by identifier, their settings as it wrote them."""
    capabilities = handshake.get("capabilities")
    declared = capabilities.get("extensions") if isinstance(capabilities, dict) else None
    if not isinstance(declared, dict):
        return {}
    return {
        str(name): copy.deepcopy(settings)
        for name, settings in declared.items()
        if isinstance(settings, dict)
    }


def surfaced_to_model(meta: Any) -> bool:
    """Whether a tool listed with *meta* may be offered to a model (MCP Apps):
    not when its ``ui.visibility`` is a list naming no ``"model"``, a tool its
    app alone calls. A tool without one, or with one that is no list, has the
    default, ``["model", "app"]``."""
    ui = meta.get("ui") if isinstance(meta, Mapping) else None
    visibility = ui.get("visibility") if isinstance(ui, Mapping) else None
    return not isinstance(visibility, list) or "model" in visibility


def checked_client_extensions(declared: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """The extensions a host has its client declare, by identifier, with their
    settings, as the client's capabilities carry them: a copy, so a later
    change to *declared* sends nothing else.

    Raises:
        ValueError: an identifier is not ``<reverse-DNS prefix>/<name>``
            (``io.modelcontextprotocol/ui``), or settings are not a JSON object.
    """
    if declared is None:
        return {}
    if not isinstance(declared, Mapping):
        raise ValueError("client_extensions maps extension identifiers to their settings")
    kept: dict[str, dict[str, Any]] = {}
    for identifier, settings in declared.items():
        if not isinstance(identifier, str) or not _EXTENSION_ID.fullmatch(identifier):
            raise ValueError(
                f"MCP extension identifier {identifier!r} is not '<reverse-DNS prefix>/<name>'"
            )
        if not isinstance(settings, Mapping):
            raise ValueError(f"settings of MCP extension {identifier!r} are not an object")
        try:
            kept[identifier] = _json(settings)
        except (ValueError, RecursionError):  # A value that holds itself.
            raise ValueError(f"settings of MCP extension {identifier!r} are not JSON") from None
    return kept


def _json(value: Any) -> Any:
    """A copy of *value* as JSON carries it: objects with text keys, arrays,
    texts, finite numbers, booleans and nulls; ``ValueError`` for anything
    else, so that nothing is sent other than what was given."""
    if value is None or isinstance(value, str | bool | int):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        raise ValueError("not a finite number")
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise ValueError("a key that is no text")
        return {key: _json(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json(item) for item in value]
    raise ValueError(f"no JSON form for {type(value).__name__}")
