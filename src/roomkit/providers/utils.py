"""Shared utilities for providers."""

from __future__ import annotations

import base64
import binascii
import contextlib
import http.client
import re
import sys
import urllib.parse
from collections.abc import AsyncGenerator, Awaitable, Callable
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


# A URI scheme (RFC 3986 §3.1): what may come before "://".
_URI_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")
# A URL's scheme and user information, as a text may write one.
# Greedy up to the last "@" before the authority ends, as without_user_information
# takes the last "@".
_URL_USER_INFORMATION = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)[^\s/?#]*@")
# A string as repr() writes it, in either quote.
_REPR = r"""'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*\""""
# A URL parser's refusals that repeat, as repr() writes it, the piece of the
# URL they cannot read, up to that piece: urllib's port that is no number,
# http.client's (a proxy's, urllib's opener connecting through it), and
# httpx's 0.27 to 0.29 (``httpx._urlparse``: a port, a host, a non-printable
# character).
_REFUSED_URL_PIECE = re.compile(
    r"(Port could not be cast to integer value as |nonnumeric port: |Invalid port: "
    r"|Invalid IPv[46] address: |Invalid IDNA hostname: "
    r"|Invalid non-printable ASCII character in URL(?: \w+ component)?, )"
    rf"(?:{_REPR})"
)
# urllib's refusal of an authority NFKC turns a character of into a delimiter,
# which writes the authority between bare quotes, whatever it holds (a quote,
# a closing backslash): up to the words that end it.
_NFKC_REFUSED = " contains invalid characters under NFKC normalization"
_NFKC_REFUSED_NETLOC = re.compile(f"netloc '.*'{_NFKC_REFUSED}")
# httpx's refusal of a proxy whose scheme it does not take writes the proxy's
# repr(): it masks a password it read as one, not the rest of a password an
# unencoded "/", "?" or "#" cut the authority on.
_UNKNOWN_PROXY_SCHEME = re.compile(rf"(Unknown scheme for proxy URL URL\()({_REPR})\)")


def without_user_information(url: str) -> str:
    """*url* as written, without its user information: its scheme and
    ``://`` when they come first, then what follows its last ``@``. Whatever
    form it is written in (no scheme, a ``/`` or a tab in the password),
    nothing before its host is kept but a scheme."""
    head, at, host = url.rpartition("@")
    if not at:
        return url
    scheme, separator, _ = head.partition("://")
    return f"{scheme}://{host}" if separator and _URI_SCHEME.fullmatch(scheme) else host


def without_urls_user_information(text: str) -> str:
    """*text* with the user information of each URL it writes left out."""
    return _URL_USER_INFORMATION.sub(r"\1", text)


def without_refused_url_pieces(text: str) -> str:
    """*text* with the piece of a URL that urllib, http.client or httpx
    repeats when it cannot read it written ``'***'``, their words kept.

    An unencoded ``/``, ``?``, ``#`` or ``@`` in a password moves where the
    parser cuts the URL, and the piece it then refuses (``Invalid port:
    's3cr'``) may be part of the password; a proxy written with no host has
    its password read as the port, and a character NFKC turns into a
    delimiter (a fullwidth at sign, U+FF20) makes urllib name the whole
    authority. Every such refusal is masked, whatever URL it names: nothing
    is guessed about what is a secret. A proxy whose scheme httpx refuses is
    named without its user information.

    Run it before :func:`without_urls_user_information`, on the parser's own
    words: a password holding ``://`` reads as a scheme to that one, which
    would leave the password's head before it.
    """
    text = _REFUSED_URL_PIECE.sub(r"\1'***'", text)
    text = _NFKC_REFUSED_NETLOC.sub(f"netloc '***'{_NFKC_REFUSED}", text)
    return _UNKNOWN_PROXY_SCHEME.sub(_proxy_without_user_information, text)


def _proxy_without_user_information(refusal: re.Match[str]) -> str:
    quote, url = refusal[2][0], refusal[2][1:-1]
    return f"{refusal[1]}{quote}{without_user_information(url)}{quote})"


def masking_url_refusal[T](read: Callable[[], T]) -> T:
    """``read()``, a URL parser's refusal that repeats a piece of the URL
    raised again as :func:`masked_url_refusal` copies it: building an HTTP
    client raises one for a proxy variable it cannot read
    (``ALL_PROXY=http://user:s3cr/et@proxy:8080`` gives ``Invalid port:
    's3cr'``, the head of the password). RoomKit builds its HTTP clients
    through it, and has the SDKs build theirs through it.

    The copy is raised once the refusal is no longer handled, so neither its
    ``__cause__`` nor its ``__context__`` holds the refusal, nor its
    traceback the parser's frames. Any other exception, and a refusal that
    repeats no piece, is raised as it is.
    """
    try:
        return read()
    except Exception as failure:
        masked = masked_url_refusal(failure)
        if masked is None:
            raise
    raise masked


async def masking_url_refusal_async[T](opening: Callable[[], Awaitable[T]]) -> T:
    """``await opening()``, a URL parser's refusal raised again as
    :func:`masked_url_refusal` copies it, as :func:`masking_url_refusal`
    does. Opening a WebSocket reads a proxy from the environment
    (``HTTPS_PROXY``, ``WSS_PROXY``, ``SOCKS_PROXY``, and ``HTTP_PROXY`` or
    ``WS_PROXY`` for ``ws://``), and websockets refuses one it cannot read
    by repeating it whole, password included: every WebSocket RoomKit
    opens, or has an SDK open, is opened through it or through
    :func:`masking_url_refusal_on_entry`."""
    try:
        return await opening()
    except Exception as failure:
        masked = masked_url_refusal(failure)
        if masked is None:
            raise
    raise masked


@contextlib.asynccontextmanager
async def masking_url_refusal_on_entry[T](
    manager: contextlib.AbstractAsyncContextManager[T],
) -> AsyncGenerator[T]:
    """*manager*, entered as :func:`masking_url_refusal_async` awaits: for
    a WebSocket opened by ``async with``. What its body raises reaches
    *manager*'s exit as is."""
    async with contextlib.AsyncExitStack() as stack:
        yield await masking_url_refusal_async(lambda: stack.enter_async_context(manager))


def masked_url_refusal(failure: Exception) -> Exception | None:
    """A copy of *failure*, of its class, without the URL pieces it repeats,
    when it is a URL parser's refusal: urllib's ``ValueError``, http.client's
    ``InvalidURL``, the ``InvalidURL`` of httpx2 or httpx, or httpx2's
    ``ValueError`` for a proxy's scheme, with :func:`without_refused_url_pieces`
    applied; websockets' ``InvalidProxy`` or ``InvalidURI``, which repeat the
    URL they refuse, with :func:`without_unread_user_information` applied to
    it. ``None`` for any other exception, and for a refusal that repeats no
    piece.

    For a code path that catches the refusal itself (PolarGrid's, which
    reads every SDK failure as a provider error): raise the copy, or what is
    raised from it, outside the handler of *failure*, where ``__context__``
    would hold *failure*, as :func:`masking_url_refusal` does.
    """
    refusal = type(failure)
    websockets_fields = _websockets_refusals().get(refusal)
    if refusal in _url_refusals():
        masked = refusal(without_refused_url_pieces(str(failure)))
    elif websockets_fields is not None:
        # Read by name: one built with keywords has no args.
        url, words = (getattr(failure, field) for field in websockets_fields)
        masked = refusal(without_unread_user_information(url), words)
    else:
        return None
    return None if str(masked) == str(failure) else masked


def _url_refusals() -> tuple[type[Exception], ...]:
    """The classes :func:`masked_url_refusal` copies: exactly these, each
    built from its message alone. httpx is read only if already imported:
    its ``InvalidURL`` cannot be raised otherwise."""
    refusals = (ValueError, http.client.InvalidURL, httpx2.InvalidURL)
    legacy = getattr(sys.modules.get("httpx"), "InvalidURL", None)
    return refusals if legacy is None else (*refusals, legacy)


# websockets' refusals of a proxy and of a URI, each built from the URL it
# refuses and its words: the attributes that hold them.
_WEBSOCKETS_REFUSALS = {"InvalidProxy": ("proxy", "msg"), "InvalidURI": ("uri", "msg")}


def _websockets_refusals() -> dict[type[Exception], tuple[str, str]]:
    """websockets' refusals, each with the attributes that hold the URL it
    refuses and its words: looked up only once websockets is imported, as
    httpx's is."""
    exceptions = sys.modules.get("websockets.exceptions")
    found = (
        (getattr(exceptions, name, None), fields) for name, fields in _WEBSOCKETS_REFUSALS.items()
    )
    return {refusal: fields for refusal, fields in found if refusal is not None}


def without_unread_user_information(url: str) -> str:
    """*url* without a password, for a refusal that repeats it whole. With
    an ``@``, its user information is left out
    (:func:`without_user_information`). With none, it is kept where it reads
    as an address (``http://proxy:8080/x``, ``proxy:3128``), and written
    ``***`` where it can hold a password: a port that does not read, a
    user's password with no host (``http://user:s3cr/et``, ``user:s3cret``),
    or no scheme before its ``://`` (``user:s3cret://x``)."""
    if "@" in url:
        return without_user_information(url)
    scheme, separator, _ = url.partition("://")
    if not separator:
        address = not any(sign in url for sign in "/?#") and _port_reads(f"//{url}")
        return url if address else "***"
    if not _URI_SCHEME.fullmatch(scheme):
        return "***"
    return url if _port_reads(url) else f"{scheme}://***"


def _port_reads(url: str) -> bool:
    """Whether urllib reads *url*'s port, or finds none."""
    try:
        urllib.parse.urlsplit(url).port  # noqa: B018 - reading it is the check
    except ValueError:
        return False
    return True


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


def parse_data_uri(url: str, *, fallback_mime: str | None = None) -> tuple[str, bytes]:
    """Split a ``data:`` URI into its media type and its decoded bytes.

    The counterpart of :func:`to_data_uri`, and the one place a payload is
    validated: every provider that accepts an image has to reject a corrupt
    one, and each doing it itself is how one of them ends up handing
    malformed bytes to a vendor and reporting the rejection as a provider
    failure rather than a caller error.

    Whitespace — an encoder that wrapped its lines — and missing padding are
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
            its payload is not base64.
    """
    if not url.startswith("data:"):
        raise ValueError(f"expected a data: URI, got a {url.split(':', 1)[0]} URL")
    header, separator, payload = url.partition(",")
    compact = "".join(payload.split())
    if not separator or not compact:
        raise ValueError("data URI carries no payload")
    mime_type = header[len("data:") :].split(";", 1)[0] or fallback_mime or "image/png"
    compact += "=" * (-len(compact) % 4)
    try:
        data = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("data URI payload is not valid base64") from exc
    return mime_type, data


def import_openai(owner: str, extra: str) -> Any:
    """The ``openai`` SDK for the client *owner* builds, or an ``ImportError``
    naming the RoomKit *extra* that installs it: when the SDK is missing, and
    when it is older than 3.

    The SDK is an optional dependency, imported where a client is built.
    RoomKit's extras install 3.x, which runs on httpx2; an environment that
    installed RoomKit without one can hold 2.x, which runs on httpx. There a
    client built, a request through an httpx2 transport failed as a lost
    connection, retried, and an httpx transport was refused for a reason
    that is not true of that SDK (measured on openai 2.54.0).
    """
    try:
        import openai
    except ImportError as exc:
        raise ImportError(
            f"openai is required for {owner}. Install it with: pip install roomkit[{extra}]"
        ) from exc
    version = getattr(openai, "__version__", None)
    major = version.partition(".")[0] if isinstance(version, str) else ""
    if major.isdigit() and int(major) < 3:
        raise ImportError(
            f"openai {version} is installed, and {owner} needs openai 3 or later. "
            f"Upgrade it with: pip install 'roomkit[{extra}]'"
        )
    return openai


def openai_http_client(
    openai_module: Any, transport: httpx2.AsyncBaseTransport | None
) -> httpx2.AsyncClient | None:
    """The OpenAI SDK's default HTTP client over *transport*; ``None`` without one.

    The AI, image and vision clients RoomKit builds on the ``openai`` SDK for
    an endpoint their config names take their ``http_client`` from here, so a
    host's ``transport=`` reaches each the same way: the seam for an outbound
    policy that judges the address actually dialled. (``OpenAIClassifier``,
    on OpenAI's own endpoint, takes a ``client=`` of the caller's instead.)
    The SDK's own class, not a bare ``httpx2.AsyncClient``, so redirects are
    still followed, each hop through the transport. Its timeout is the one
    the SDK client is built with, applied per request.
    The pool and its limits are the transport's; httpx2 reads no environment
    proxy beside a transport. Closing the SDK client closes it, and the
    transport with it.

    The SDK runs on httpx2 (openai 3.x), so the transport is an httpx2 one;
    one built on ``httpx`` raises ``TypeError`` (:func:`refuse_httpx_transport`).

    *openai_module* is the ``openai`` module the caller imported: the SDK is
    an optional dependency, imported where it is needed.
    """
    if transport is None:
        return None
    refuse_httpx_transport(transport, "the openai SDK")
    client: httpx2.AsyncClient = openai_module.DefaultAsyncHttpxClient(transport=transport)
    return client


def refuse_httpx_transport(transport: object, client: str) -> None:
    """Raise ``TypeError`` for a transport built on ``httpx`` alone, where
    *client*, which the message names (``"the openai SDK"``, a provider's
    class name), runs on httpx2.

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


def openai_timeout(openai_module: Any, config: HTTPTimeouts) -> httpx2.Timeout:
    """The OpenAI SDK's own ``Timeout`` for a client, from its config.

    The connect/read split of :func:`http_timeout_from`, on the type the SDK
    runs on: openai 3.x is built on httpx2 and installs no ``httpx``, so an
    ``httpx.Timeout`` is not there to build in a host that installed the SDK
    alone.

    *openai_module* is the ``openai`` module the caller imported.
    """
    timeout: httpx2.Timeout = openai_module.Timeout(config.timeout, connect=config.connect_timeout)
    return timeout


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
    built on httpx builds (ollama, polargrid-sdk).

    httpx is no dependency of RoomKit, so it is imported here rather than at
    module level; the SDK that calls for it depends on it, and its provider
    has imported the SDK before reaching this function.
    """
    try:
        import httpx
    except ImportError as exc:
        raise ImportError(
            "httpx is required to build a provider's HTTP timeout; the SDK that "
            "needs it (ollama, polargrid-sdk) installs it"
        ) from exc
    return httpx.Timeout(config.timeout, connect=config.connect_timeout)
