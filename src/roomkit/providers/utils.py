"""Shared utilities for providers."""

from __future__ import annotations

import base64
import binascii
import string
import sys
from typing import TYPE_CHECKING, Any, Protocol

import httpx2
from pydantic import ConfigDict

if TYPE_CHECKING:
    import httpx

    from roomkit.models.event import RoomEvent


# pydantic's ValidationError repeats the input it refused, a whole config's when
# a field is missing: a config holding a secret sets this, so its error never
# prints the secret.
KEEP_SECRETS_OUT_OF_ERRORS = ConfigDict(hide_input_in_errors=True)


class HTTPTimeouts(Protocol):
    """The two timeout knobs every HTTP provider config carries."""

    timeout: float
    connect_timeout: float


async def _aclose_stream(stream: Any) -> None:
    """Join an iterator's finalizer when its contract supports explicit close."""
    close = getattr(stream, "aclose", None)
    if close is not None:
        await close()


def exception_text(exc: BaseException) -> str:
    """An exception's words, or its type's name when it carries none.

    httpx's ``ReadError`` and ``ReadTimeout``, or a bare ``TimeoutError``,
    have an empty ``str()``: a failure reported by its text is never left
    without one.
    """
    return str(exc) or type(exc).__name__


def extract_event_text(event: RoomEvent) -> str:
    """The text a transport can send for ``event``: the content's body, or ``""``.

    ``TextContent``, ``RichContent``, ``SystemContent`` and ``TemplateContent``
    carry a body; media, location and tool-call content carry none and yield
    the empty string, which the transports answer with ``empty_message``. A
    template with no body yields the empty string too, never ``"None"``.
    The memory layer reads events through
    :func:`roomkit.memory.token_estimator.extract_event_text`, which builds on
    this one and keeps a rendering for content that has no text.
    """
    body = getattr(event.content, "body", None)
    return body if isinstance(body, str) else ""


def to_data_uri(data: bytes, mime_type: str) -> str:
    """Encode raw bytes as the ``data:<mime>;base64,<payload>`` URI RoomKit carries images in."""
    return f"data:{mime_type};base64,{base64.b64encode(data).decode('ascii')}"


def is_base64_data_uri(url: str) -> bool:
    """Whether the payload of the ``data:`` URI *url* is base64: its
    header's last parameter is ``base64``, in any case, white space around it
    aside (RFC 2397). Any other payload is percent-encoded octets."""
    _, *parameters = url.partition(",")[0].split(";")
    return bool(parameters) and parameters[-1].strip().lower() == "base64"


def parse_data_uri(url: str, *, fallback_mime: str | None = None) -> tuple[str, bytes]:
    """Split a ``data:`` URI into its media type and its decoded bytes.

    The counterpart of :func:`to_data_uri`, and the one place a payload is
    validated: every provider that accepts an image has to reject a corrupt
    one, and each doing it itself is how one of them ends up handing
    malformed bytes to a vendor and reporting the rejection as a provider
    failure rather than a caller error.

    A payload is base64 when the header's last parameter says so
    (``;base64``, in any case), and otherwise percent-encoded octets, decoded
    as such (RFC 2397): ``data:text/plain,a%20b`` holds ``b"a b"``. In base64,
    whitespace — an encoder that wrapped its lines — and missing padding are
    repaired, so the bytes, and anything re-encoded from them, are canonical
    whatever the caller's URI carried. Anything else is refused: a character
    outside the alphabet, a length no padding can complete.

    Args:
        url: The URI to split.
        fallback_mime: Media type to use when the URI declares none. ``None``
            falls back to ``image/png``.

    Returns:
        ``(mime_type, data)``.

    Raises:
        ValueError: If *url* is not a ``data:`` URI, carries no payload, or
            its base64 payload does not decode.
    """
    if not url.startswith("data:"):
        raise ValueError(f"expected a data: URI, got a {url.split(':', 1)[0]} URL")
    header, _, payload = url.partition(",")
    kind = header[len("data:") :].split(";", 1)[0]
    mime_type = kind or fallback_mime or "image/png"
    if is_base64_data_uri(url):
        return mime_type, _base64_payload(payload)
    if not payload:
        raise ValueError("data URI carries no payload")
    return mime_type, _percent_decoded(payload)


# Translation tables flagging a byte with 1: a hex digit, a ``%``.
_HEX_DIGITS = bytes(byte in string.hexdigits.encode() for byte in range(256))
_PERCENT_SIGNS = bytes(byte == ord("%") for byte in range(256))
# XOR-ed into an escape's ``%``, it writes 0xFF, a byte UTF-8 never writes.
_TO_MARKER = ord("%") ^ 0xFF


def _percent_decoded(payload: str) -> bytes:
    """The octets a percent-encoded *payload* writes: its UTF-8 bytes, each
    ``%`` and two hex digits read as the byte they name, any other ``%`` kept
    as written, as :func:`urllib.parse.unquote_to_bytes` reads them.

    It runs inside a send, on the event loop, so it works in passes over the
    whole buffer rather than a Python step per ``%``: ``unquote_to_bytes``
    took 1.4 s on ten megabytes of ``%`` (RMK-2425).
    """
    data = payload.encode("utf-8")
    if b"%" not in data:
        return data
    # unicode_escape, which decodes the escapes below, reads "\\" as "\".
    data = data.replace(b"\\", b"\\\\")
    # The buffer as one integer: a flag shifted left by 8 stands on the byte
    # before its own, so an escape's "%" is one with a hex digit 1 and 2
    # bytes after it.
    hex_digits = int.from_bytes(data.translate(_HEX_DIGITS))
    percent_signs = int.from_bytes(data.translate(_PERCENT_SIGNS))
    escapes = percent_signs & (hex_digits << 8) & (hex_digits << 16)
    marked = (int.from_bytes(data) ^ escapes * _TO_MARKER).to_bytes(len(data))
    # "\xHH" decodes to the character U+00HH, which latin-1 writes as byte HH;
    # every other byte comes back as it was.
    return marked.replace(b"\xff", b"\\x").decode("unicode_escape").encode("latin-1")


def _base64_payload(payload: str) -> bytes:
    """The bytes of a ``data:`` URI's base64 *payload*, whitespace and
    missing padding repaired."""
    compact = "".join(payload.split())
    if not compact:
        raise ValueError("data URI carries no payload")
    compact += "=" * (-len(compact) % 4)
    try:
        return base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("data URI payload is not valid base64") from exc


def refuse_httpx_transport(transport: object, client: str) -> None:
    """Raise ``TypeError`` for a transport built on ``httpx`` alone, where
    the named *client* runs on httpx2.

    An httpx2 client takes any object as its transport. Handed an httpx one,
    it lets the request out through it, then fails on the response with a
    bare ``AssertionError`` (measured with ``httpx.MockTransport`` on openai
    3.57.0): the caller is told nothing, after the vendor may have run the
    request. httpx is read only if already imported: a transport of its
    cannot exist otherwise.
    """
    legacy = sys.modules.get("httpx")
    if legacy is None or not isinstance(transport, legacy.AsyncBaseTransport):
        return
    if isinstance(transport, httpx2.AsyncBaseTransport):
        return
    raise TypeError(
        f"transport is an httpx transport ({type(transport).__name__}), and {client} "
        "runs on httpx2: build it on httpx2.AsyncBaseTransport instead"
    )


def http_timeout(config: HTTPTimeouts) -> httpx2.Timeout:
    """The ``httpx2.Timeout`` a provider hands its HTTP client or SDK, from its config."""
    return http_timeout_from(config.timeout, config.connect_timeout)


def http_timeout_from(timeout: float, connect_timeout: float) -> httpx2.Timeout:
    """Build the ``httpx2.Timeout`` that splits the connect from the read.

    ``timeout`` is the read/write/pool budget, sized for the slowest response
    the caller expects; ``connect_timeout`` bounds the TCP connect alone.
    Handing the client the bare float instead applies the read budget to the
    connect too, so a host that no longer accepts connections is only given up
    on once the kernel exhausts its SYN retries (about two minutes), whatever
    the configured value.

    For a client on httpx2. One on ``httpx`` takes :func:`httpx_timeout`:
    each package takes its own ``Timeout`` alone. httpx2 refuses httpx's with
    ``TypeError`` when the client is built; httpx builds with httpx2's, then
    fails every request with ``TypeError`` (``unsupported operand type(s) for
    +: 'float' and 'Timeout'``).
    """
    return httpx2.Timeout(timeout, connect=connect_timeout)


def httpx_timeout(config: HTTPTimeouts) -> httpx.Timeout:
    """:func:`http_timeout` for a client on ``httpx``: the one an SDK still
    built on httpx builds (polargrid-sdk).

    httpx is no dependency of RoomKit, so it is imported here rather than at
    module level; the SDK that calls for it depends on it, and its provider
    has imported the SDK before reaching this function.
    """
    try:
        import httpx
    except ImportError as exc:
        raise ImportError(
            "httpx is required to build a provider's HTTP timeout; the SDK that "
            "needs it (polargrid-sdk) installs it"
        ) from exc
    return httpx.Timeout(config.timeout, connect=config.connect_timeout)
