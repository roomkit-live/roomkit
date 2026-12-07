"""MCPToolProvider — bridge MCP servers into RoomKit's AITool/ToolHandler system."""

from __future__ import annotations

import asyncio
import copy
import functools
import json
import logging
import math
import os
import re
import warnings
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from types import TracebackType
from typing import Any
from urllib.parse import urlsplit

import httpx2
from pydantic import ValidationError

from roomkit._text import bounded_text, is_label
from roomkit.core.exceptions import ToolFailedError, UnservedToolCallError
from roomkit.providers._url_refusal import masking_url_refusal
from roomkit.providers.ai.base import AITool, some_vendor_accepts_tool_name
from roomkit.tools._mcp_capture import WireCapture
from roomkit.tools._mcp_check_thread import off_loop
from roomkit.tools._mcp_freshness import ListingFreshness, listing_ttl_ms
from roomkit.tools._mcp_output_schema import SchemaReading, read_schema
from roomkit.tools._mcp_questions import (
    InputRequired,
    MCPQuestionHandler,
    Questions,
    Retry,
    ServerTime,
    Subject,
    input_required,
)
from roomkit.tools._mcp_result import (
    check_structured_content,
    error_text,
    handler_result,
    text_body,
)
from roomkit.tools._mcp_tasks import TaskGiven, Tasks, gives_a_task
from roomkit.tools._mcp_wire import (
    RAW_RESULT,
    checked_client_extensions,
    compatible_handshake,
    host_params,
    host_result,
    resource_result,
    resource_uri,
    server_extensions,
    server_info,
    surfaced_to_model,
)
from roomkit.tools.compose import ToolHandler, ToolResult
from roomkit.tools.context import turn_admits_alias
from roomkit.tools.policy import alias_server, served_tool_name

logger = logging.getLogger("roomkit.tools.mcp")


_NAME_LIMIT = 128
"""The longest tool name kept, in characters: the longest a vendor accepts."""

_DESCRIPTION_LIMIT = 4096
"""The longest tool description kept, in characters: a longer one is cut at a
word (RFC §21.2)."""

_SCHEMA_LIMIT = 32 * 1024
"""The largest parameters' schema kept, serialized, in bytes: a tool with a
larger one is left out (RFC §21.2)."""

_TOOL_LIMIT = 512
"""The most tools a server's listing keeps (RFC §21.2)."""

_NEGOTIATION = frozenset({"server/discover", "initialize"})
"""The requests a connection agrees on the protocol with: the result kept is
the one of whichever the server answered."""


@asynccontextmanager
async def _opened(read: Any, write: Any) -> AsyncGenerator[tuple[Any, Any]]:
    """A transport already open, as the SDK's client enters one: its streams."""
    yield read, write


def _http_client(
    headers: dict[str, str] | None = None, timeout: Any = None, auth: Any = None
) -> Any:
    """The SDK's HTTP client (``create_mcp_http_client``), built through
    :func:`masking_url_refusal`: a proxy variable it cannot read is refused
    without the piece of it the refusal repeats. It is the SSE transport's
    ``httpx_client_factory``."""
    from mcp.client.streamable_http import create_mcp_http_client

    return masking_url_refusal(
        lambda: create_mcp_http_client(headers=headers, timeout=timeout, auth=auth)
    )


def _streamable_http_client(headers: dict[str, str] | None) -> httpx2.AsyncClient:
    """The Streamable HTTP transport's client. A call waits for its answer as
    long as its caller does, and never for a free connection (as roomkit-rs's):
    reaching the bound the SDK's client puts on either ends the whole session,
    and a call nobody waits for any more may keep its connection."""
    return masking_url_refusal(
        lambda: httpx2.AsyncClient(
            headers=headers,
            timeout=httpx2.Timeout(_HTTP_TIMEOUT, read=None),
            limits=httpx2.Limits(max_connections=None, max_keepalive_connections=20),
            event_hooks={"request": [_bound_a_session_s_end]},
        )
    )


async def _bound_a_session_s_end(request: httpx2.Request) -> None:
    """Nobody waits for the answer to the ``DELETE`` sent on closing."""
    if request.method == "DELETE":
        request.extensions["timeout"] = httpx2.Timeout(_SESSION_END_TIMEOUT).as_dict()


def _leaf(failures: BaseExceptionGroup[Any]) -> BaseException:
    """The first failure inside *failures*, out of every group around it."""
    failure: BaseException = failures
    while isinstance(failure, BaseExceptionGroup):
        failure = failure.exceptions[0]
    return failure


def _definition(tool: Any, target: str) -> AITool | None:
    """The definition of a listed MCP tool, as its server declared it and
    bounded (RFC §21.2), or ``None`` for one no model can be handed: a name no
    provider accepts or longer than the longest a vendor takes (RFC §6.7), or
    a parameters' schema over :data:`_SCHEMA_LIMIT` bytes. Skipped with a
    warning, so the server's other tools stay usable. A description over
    :data:`_DESCRIPTION_LIMIT` characters is cut at a word."""
    name = tool.name
    if len(name) > _NAME_LIMIT or not some_vendor_accepts_tool_name(name):
        logger.warning(
            "MCP tool %r skipped: no provider accepts its name (server %s)",
            name[:_NAME_LIMIT],
            target,
        )
        return None
    parameters = tool.input_schema if tool.input_schema else {}
    schema = json.dumps(parameters, ensure_ascii=False, separators=(",", ":"))
    if len(schema.encode()) > _SCHEMA_LIMIT:
        logger.warning(
            "MCP tool %r of %s skipped: its parameters' schema is over %d bytes",
            name,
            target,
            _SCHEMA_LIMIT,
        )
        return None
    description = tool.description or ""
    if len(description) > _DESCRIPTION_LIMIT:
        logger.warning(
            "MCP tool %r of %s: its description is cut to %d characters",
            name,
            target,
            _DESCRIPTION_LIMIT,
        )
    return AITool(
        name=name,
        description=bounded_text(description, _DESCRIPTION_LIMIT),
        parameters=parameters,
        tags=_published_tags(getattr(tool, "meta", None)),
    )


def _published_tags(meta: Any) -> list[str]:
    """The tags FastMCP wrote in a tool's ``_meta["fastmcp"]["tags"]``, so Tool
    Search can match the tool cross-lingually. Optional metadata of a server: what
    is no list of texts is left out, and costs it no tool."""
    fastmcp = meta.get("fastmcp") if isinstance(meta, dict) else None
    tags = fastmcp.get("tags") if isinstance(fastmcp, dict) else None
    return [tag for tag in tags if isinstance(tag, str)] if isinstance(tags, list) else []


_MAX_LIST_PAGES = 1000
"""Pages of ``tools/list`` read at most: a bound on a server whose cursor never
ends, far above any real catalogue."""


async def _list_tools(
    read_page: Callable[[Any], Awaitable[dict[str, Any]]], target: str
) -> list[Any]:
    """Every tool the server lists, following its cursor across pages (RFC §21.2).

    *read_page* reads one page, given its parameters, as the server sent it;
    the SDK's model of a listing checks it, no stricter than RoomKit's
    reading. The SDK's session would check a page against the negotiated
    revision's schema, where a tool whose ``inputSchema`` names no ``type``
    fails the whole listing.

    The reading stops where it stands, with a warning naming *target*, when the
    server pages on without bringing anything new (an empty page that still
    carries a cursor, a cursor handed out twice) or past
    :data:`_MAX_LIST_PAGES`: a server that pages forever must not hold the
    connection open forever.
    """
    from mcp.types import ListToolsResult, PaginatedRequestParams

    tools: list[Any] = []
    seen: set[str] = set()
    params: Any = None
    for _ in range(_MAX_LIST_PAGES):
        page = ListToolsResult.model_validate(_unenveloped(await read_page(params)), by_name=False)
        tools.extend(page.tools)
        cursor = page.next_cursor
        if not isinstance(cursor, str) or not cursor:
            return tools
        if not page.tools or cursor in seen:
            break
        seen.add(cursor)
        params = PaginatedRequestParams(cursor=cursor)
    logger.warning(
        "MCP server %s pages tools/list without end; keeping the %d tools read",
        target,
        len(tools),
    )
    return tools


_DEFAULT_CALL_TIMEOUT = 30.0
"""Seconds a call to the server waits: one default shared by
:meth:`MCPToolProvider.call_tool`, :meth:`~MCPToolProvider.call_tool_result`,
:meth:`~MCPToolProvider.read_resource` and :meth:`~MCPToolProvider.request`, so
they cannot drift apart. The tool handler has none: its channel's is the
bound."""

_HTTP_TIMEOUT = 30.0
"""Seconds connecting to an HTTP server, or sending to it, may take."""

_SESSION_END_TIMEOUT = 2.0
"""Seconds each step of the request that ends an HTTP session may take
(roomkit-rs's too): closing does not wait longer for a silent server."""

# The seconds connecting to a server may take by default: the handshake and
# the listing, and for a server RoomKit starts its start, a first start that
# fetches its package included (roomkit-rs's default too).
_CONNECT_TIMEOUT = 60.0

# Headers the HTTP transports write themselves: HTTP's framing and MCP's
# negotiation (its session, its protocol version), which a caller's value
# would contradict (roomkit-rs's McpHttp refuses the same).
_TRANSPORT_HEADERS = frozenset(
    {
        "accept",
        "content-type",
        "content-length",
        "host",
        "connection",
        "transfer-encoding",
        "last-event-id",
        "upgrade",
        "te",
        "trailer",
        "proxy-authorization",
    }
)
_HEADER_NAME = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")
_HEADER_VALUE = re.compile(r"[\t\x20-\x7e]*")
_MAX_HEADERS = 32
_MAX_HEADER_VALUE_BYTES = 8192


# Upper bound for publishing a structured result on the tool-call context
# (serialized size). Tool-call events ride the room event pipeline — DB rows,
# WebSocket broadcasts, audit — so a pathological multi-megabyte payload must
# not tag along; every realistic widget payload is far below this.
_STRUCTURED_CONTENT_MAX_BYTES = 512 * 1024


def _acknowledged(_result: dict[str, Any]) -> dict[str, Any]:
    """What the SDK reads in place of a host request's result."""
    return {}


def _keep_verdict(
    readings: dict[str, asyncio.Task[Any]], name: str, reading: asyncio.Task[Any]
) -> None:
    """Forget *reading* of tool *name*'s schema unless it gave a verdict.
    Its error is retrieved, so that it is not reported unread when every
    call awaiting it was cancelled."""
    if (reading.cancelled() or reading.exception() is not None) and readings.get(name) is reading:
        del readings[name]


def _retrieved(task: asyncio.Task[Any]) -> None:
    """Read an abandoned call's outcome, so its error is not reported unread."""
    if not task.cancelled():
        task.exception()


_ENVELOPE = {"resultType": "complete", "ttlMs": 0, "cacheScope": "private"}
"""The members MCP 2026-07-28 requires of a cacheable result, which the SDK
checks on a 2026-07-28 connection (its earlier revisions drop them). What the
provider shows the SDK carries these, whatever the server sent, and its own
reading of a listing leaves them out; it reads a listing's ``ttlMs`` apart,
for its freshness (``_mcp_freshness``)."""


def _unenveloped(result: dict[str, Any]) -> dict[str, Any]:
    """*result* without the envelope the provider does not read."""
    return {name: value for name, value in result.items() if name not in _ENVELOPE}


def _empty_listing(_result: dict[str, Any]) -> dict[str, Any]:
    """What the SDK reads in place of a ``tools/list`` page on a connection of
    an earlier revision: the provider reads the page itself."""
    return {"tools": []} | _ENVELOPE


def _headed_listing(result: dict[str, Any]) -> dict[str, Any]:
    """What the SDK reads in place of a ``tools/list`` page on a 2026-07-28
    connection: the tools whose arguments the protocol mirrors into
    ``Mcp-Param-*`` headers (``x-mcp-header``), by their name and input
    schema alone, so that its calls of them carry those headers. The
    provider reads the page itself."""
    tools = result.get("tools")
    headed = [
        {"name": tool["name"], "inputSchema": tool["inputSchema"]}
        for tool in (tools if isinstance(tools, list) else [])
        if isinstance(tool, dict)
        and isinstance(tool.get("name"), str)
        and _headed(tool.get("inputSchema"))
    ]
    return {"tools": headed} | _ENVELOPE


def _headed(schema: Any) -> bool:
    """Whether *schema* mirrors an argument into a header, by annotations
    MCP 2026-07-28 accepts, and is one the SDK's own reading of a tool
    accepts (an object's): a tool it would refuse would make it refuse the
    page it is shown, the headers of every other tool on it with it."""
    from mcp.shared.inbound import find_invalid_x_mcp_header, x_mcp_header_map

    return (
        isinstance(schema, dict)
        and schema.get("type") == "object"
        and find_invalid_x_mcp_header(schema) is None
        and bool(x_mcp_header_map(schema))
    )


def _wrongly_headed(schema: Any) -> str | None:
    """Why *schema*'s ``x-mcp-header`` annotations are invalid, if they are."""
    from mcp.shared.inbound import find_invalid_x_mcp_header

    return find_invalid_x_mcp_header(schema) if isinstance(schema, dict) else None


@functools.cache
def _request_types() -> tuple[Any, Any]:
    """The SDK's type for a request it does not model, and the same for one
    about a task. Its session reads the type for the headers a method needs: a
    task's names the task (``Mcp-Name``), any other needs none."""
    from mcp.types import Request

    class OfATask(Request[dict[str, Any], str]):
        name_param = "taskId"

    return Request[dict[str, Any], str], OfATask


def _host_request(method: str, params: Any) -> Any:
    """A request of *method*, which the SDK does not model."""
    plain, of_a_task = _request_types()
    names_a_task = method.startswith("tasks/") and isinstance((params or {}).get("taskId"), str)
    return (of_a_task if names_a_task else plain)(method=method, params=params)


async def _asked(session: Any, capture: WireCapture, request: Any, meta: Any) -> dict[str, Any]:
    """The server's own result of *request*, whose ``_meta`` its caller wrote
    as *meta*."""
    # Read off the wire: the SDK's ``Result`` keeps only the fields it models,
    # and checks a method it knows against its schema. It reads an empty result
    # instead, which a method it knows refuses once the server's own result is
    # already read.
    with capture.ticket(_acknowledged, meta) as ticket:
        try:
            await session.send_request(request, RAW_RESULT)
        except ValidationError:
            if ticket.result is None:
                raise
    return host_result(ticket.taken())


def _empty_read(_result: dict[str, Any]) -> dict[str, Any]:
    """What the SDK reads in place of a ``resources/read`` result."""
    return {"contents": []} | _ENVELOPE


def _called(result: dict[str, Any]) -> dict[str, Any]:
    """What the SDK reads of a ``tools/call`` result on a 2026-07-28
    connection: the result, or an empty one in place of what the server asks
    before it gives it, and of the task it gives for it."""
    if input_required(result) or gives_a_task(result):
        return {"content": [], "resultType": "complete"}
    return result


_MESSAGE_LIMIT = 4 * 1024 * 1024
"""The largest event a Streamable HTTP response's SSE stream may carry, and
the largest message over stdio, in bytes: a larger one fails the request it
answers (``MCPError``), the connection going on. roomkit-rs's bound on any
MCP message. The SDK's default SSE bound would be 1 MiB; its stdio reader has
none, so a stdio message is refused once read (``WireCapture``), measured as
the SDK writes it back as JSON: compact, without the members it does not
model, where roomkit-rs counts the bytes of the line."""


def _publish_structured_content(result: Any) -> None:
    """Expose ``CallToolResult.structuredContent`` to the tool-call context.

    The ToolHandler contract renders results for the model (text, or content
    parts), which large-result eviction may later bound. UI surfaces
    (MCP Apps widgets) need the structured payload verbatim, so it travels
    out-of-band on the ToolCallContext when one is active.
    """
    structured = result.structured_content
    if not isinstance(structured, dict):
        return
    from roomkit.tools.context import _current_tool_call

    ctx = _current_tool_call.get()
    if ctx is None:
        return
    try:
        if len(json.dumps(structured)) > _STRUCTURED_CONTENT_MAX_BYTES:
            logger.warning(
                "structuredContent dropped: exceeds %d bytes", _STRUCTURED_CONTENT_MAX_BYTES
            )
            return
    except (TypeError, ValueError):
        return
    ctx.structured_content = structured


def _check_label(label: str | None) -> None:
    """Refuse a *label* that cannot name its server in an alias
    ``mcp__<label>__<tool>``: one that is not an identifier (the rule of the
    host's other labels, ``is_label``), or holds ``__`` or ends with ``_``,
    which would make the alias read another server (``crm_`` gives
    ``mcp__crm___delete``, server ``crm``)."""
    if label is None:
        return
    if not is_label(label) or "__" in label or label.endswith("_"):
        raise ValueError(
            f"MCP server label {label!r} cannot name its server in an alias: use "
            "letters, digits and '_ . -', 64 at most, no '__' and no final '_'"
        )


def _check_endpoint(url: str) -> None:
    """Refuse an endpoint *url* the HTTP transports cannot reach as given:
    one that is not HTTP(S) or names no host, or carries credentials (sent
    on to every log and proxy the URL reaches: pass them as a header) or a
    fragment, which no request carries."""
    try:
        parts = urlsplit(url)
        _port = parts.port
    except ValueError:
        raise ValueError("invalid MCP endpoint URL") from None
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or "#" in url
    ):
        raise ValueError("use an HTTP(S) MCP endpoint without URL credentials or a fragment")


def _check_headers(headers: Mapping[str, str]) -> None:
    """Refuse *headers* the HTTP transports cannot send as given: an invalid
    name or value, a value over 8192 bytes, more than 32 headers, or one the
    transport writes itself (:data:`_TRANSPORT_HEADERS`, ``mcp-*``)."""
    names: set[str] = set()
    for name, value in headers.items():
        if not isinstance(name, str) or not _HEADER_NAME.fullmatch(name):
            raise ValueError(f"invalid MCP header name {name!r}")
        lowered = name.lower()
        if lowered.startswith("mcp-") or lowered in _TRANSPORT_HEADERS:
            raise ValueError(f"MCP header {name!r} is reserved for the transport")
        if not isinstance(value, str):
            raise ValueError(f"invalid value for MCP header {name!r}")
        if len(value.encode()) > _MAX_HEADER_VALUE_BYTES:
            raise ValueError(f"MCP header {name!r} exceeds {_MAX_HEADER_VALUE_BYTES} bytes")
        if not _HEADER_VALUE.fullmatch(value):
            raise ValueError(f"invalid value for MCP header {name!r}")
        names.add(lowered)
    if len(names) > _MAX_HEADERS:
        raise ValueError(f"more than {_MAX_HEADERS} MCP headers")


def _announces_tool_changes(init: dict[str, Any]) -> bool:
    """Whether the server's negotiated result declares ``tools.listChanged``."""
    capabilities = init.get("capabilities")
    tools = capabilities.get("tools") if isinstance(capabilities, dict) else None
    return isinstance(tools, dict) and tools.get("listChanged") is True


def _apps_alone(listed: Sequence[Any]) -> frozenset[str]:
    """The names a definition in *listed* gives an MCP App alone (a
    ``ui.visibility`` list naming no ``"model"``): no handler serves one of
    them unless the catalogue offers the model a definition of that name."""
    return frozenset(
        tool.name for tool in listed if not surfaced_to_model(getattr(tool, "meta", None))
    )


class MCPToolProvider:
    """Discover and invoke tools from an MCP server.

    Three transports: ``streamable_http`` (default) and ``sse`` for a server
    reached by URL, and ``stdio`` for a server RoomKit starts as a subprocess
    and talks to over its stdin/stdout — the way most MCP servers are run.

    Usage::

        async with MCPToolProvider.from_url("http://localhost:8000/mcp") as mcp:
            tools = mcp.get_tools()          # list[AITool]
            handler = mcp.as_tool_handler()   # ToolHandler for AIChannel

        async with MCPToolProvider.from_command("uvx", ["mcp-server-time"]) as mcp:
            ...

    The tools are listed on entry; no call lists them again (RFC §21.2).
    Given among a channel's ``tools``, the provider is a
    :class:`~roomkit.tools.ToolSource`: the channel reads
    :meth:`current_tools` at the start of each turn, which lists the server's
    tools again when the listing held is stale (its ``ttlMs`` elapsed, or a
    change the server announced), so a tool the server adds is offered from
    the next turn on. ``discover=False`` connects without listing, for a host
    that only reads the server's resources.

    ``label`` is the host's name for the server, the ``<server>`` of an MCP
    alias ``mcp__<server>__<tool>`` (RFC §21.2): the handler of a labelled
    provider serves only the aliases that name it, so an alias runs on the
    server it names. Without a label the handler serves an alias whatever
    server it names; give one wherever a host composes several servers.

    Enter and exit it in the same task (``async with``): the MCP SDK's
    transports hold anyio cancel scopes that must close where they opened.
    """

    def __init__(
        self,
        url: str | None = None,
        *,
        transport: str = "streamable_http",
        tool_filter: Callable[[str], bool] | None = None,
        headers: dict[str, str] | None = None,
        command: str | None = None,
        args: Sequence[str] = (),
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        discover: bool = True,
        label: str | None = None,
        connect_timeout: float | None = None,
        protocol: str = "auto",
        propagate_trace_context: bool = False,
        client_extensions: dict[str, dict[str, Any]] | None = None,
        question_handler: MCPQuestionHandler | None = None,
    ) -> None:
        _check_label(label)
        if transport not in ("streamable_http", "sse", "stdio"):
            raise ValueError(f"Unsupported transport: {transport!r}")
        if protocol not in ("auto", "legacy"):
            raise ValueError(f"protocol must be 'auto' or 'legacy', not {protocol!r}")
        if transport == "stdio":
            if not command:
                raise ValueError("the stdio transport needs a command to start the server")
            if url or headers:
                raise ValueError("url and headers are for the HTTP transports, not stdio")
        else:
            if not url:
                raise ValueError(f"the {transport} transport needs a url")
            if command or args or env is not None or cwd is not None:
                raise ValueError(f"command, args, env and cwd are for stdio, not {transport}")
            _check_endpoint(url)
            _check_headers(headers or {})
        if transport == "sse":
            warnings.warn(
                "MCP's HTTP+SSE transport is deprecated by the MCP 2026-07-28 revision: "
                "use streamable_http",
                DeprecationWarning,
                # Attributed to the host's call, through from_url as well.
                skip_file_prefixes=(os.path.dirname(__file__),),
            )
        self._url = url
        self._transport = transport
        self._tool_filter = tool_filter
        self._headers = headers or {}
        self._command = command
        self._args = list(args)
        self._env = env
        self._cwd = cwd
        # Every connection is bounded (RFC §21.2): a server that accepts it
        # and never answers would hold its host for ever.
        self._connect_timeout = _CONNECT_TIMEOUT if connect_timeout is None else connect_timeout
        self._discover = discover
        self._label = label
        self._protocol = protocol
        self._propagate_trace_context = propagate_trace_context
        self._client_extensions = checked_client_extensions(client_extensions)
        self._question_handler = question_handler
        self._session: Any = None
        self._capture: WireCapture | None = None
        # Whether the connection speaks MCP 2026-07-28 (a discovery agreed).
        self._modern = False
        self._abandoned: set[asyncio.Task[Any]] = set()
        self._stack: AsyncExitStack | None = None
        self._tools: list[AITool] = []
        self._tool_set: set[str] = set()
        # The listed names an MCP App alone calls, whatever the filter says:
        # no tool handler serves them unless the model is offered the name.
        self._apps_alone: frozenset[str] = frozenset()
        self._tool_meta: dict[str, dict[str, Any]] = {}
        self._output_schemas: dict[str, dict[str, Any]] = {}
        # Each tool's schema as read, once per listing, at its first result:
        # the reading in progress, which concurrent calls share.
        self._schema_readings: dict[str, asyncio.Task[SchemaReading]] = {}
        self._server_extensions: dict[str, dict[str, Any]] = {}
        self._instructions: str | None = None
        self._server_info: dict[str, Any] = {}
        # When the listing held is stale, for current_tools (RFC §21.2).
        self._freshness = ListingFreshness(modern=False, announces=False, target="")
        # The tasks the server runs for this connection's calls.
        self._tasks: Tasks | None = None
        self._relisting = asyncio.Lock()
        self._connected = False

    @classmethod
    def from_url(
        cls,
        url: str,
        *,
        transport: str = "streamable_http",
        tool_filter: Callable[[str], bool] | None = None,
        headers: dict[str, str] | None = None,
        discover: bool = True,
        label: str | None = None,
        connect_timeout: float = _CONNECT_TIMEOUT,
        protocol: str = "auto",
        propagate_trace_context: bool = False,
        client_extensions: dict[str, dict[str, Any]] | None = None,
        question_handler: MCPQuestionHandler | None = None,
    ) -> MCPToolProvider:
        """Create an MCPToolProvider for the given URL.

        The provider is not connected until used as an async context manager.

        Args:
            url: MCP server URL: HTTP(S), naming a host, with no credentials
                (pass them as a header) and no fragment.
            transport: ``"streamable_http"`` (default) or ``"sse"``.
            tool_filter: Optional predicate to include only matching tool names.
            headers: Optional HTTP headers sent with every request: 32 at
                most, each value 8192 bytes at most, none the transport writes
                itself (``Accept``, ``Content-Type``, ``Host``, ``mcp-*``...).
            discover: List the server's tools on entry (the default). ``False``
                connects without listing, for a host that only reads
                resources: :meth:`get_tools` and :meth:`tool_meta` are then
                empty, and no call is checked against an output schema.
            label: The host's name for the server, the ``<server>`` of an
                MCP alias ``mcp__<server>__<tool>``: letters, digits and
                ``_ . -``, 64 at most, no ``__`` and no final ``_`` (either
                would make an alias read another server). The tool handler then serves
                only the aliases naming this server. ``None`` (the default)
                serves an alias whatever server it names.
            connect_timeout: The seconds entering may take: the protocol's
                negotiation and the listing of the tools. Past it the
                connection is closed, its session deleted, and entering raises
                :class:`TimeoutError`.
            protocol: How the connection agrees on the MCP revision.
                ``"auto"`` (the default) probes the server's discovery
                (``server/discover``, MCP 2026-07-28) and falls back to the
                ``initialize`` handshake for a server of an earlier revision;
                ``"legacy"`` goes straight to the handshake, for a server that
                fails on the probe (a Python server on ``mcp`` 1.9.3 or
                earlier) or leaves it unanswered. The ``sse`` transport,
                which 2026-07-28 does not define, always takes the handshake.
            propagate_trace_context: Carry on each request the trace
                context of the kit's current span, as the kit's telemetry
                provider names it to another process (its
                :meth:`~roomkit.telemetry.TelemetryProvider.inject_context`:
                W3C ``traceparent``, ``tracestate``, ``baggage`` in the
                request's ``_meta``), unless a :meth:`request`'s caller writes
                a trace context of its own there, which goes whole instead.
                The application's current span never goes out; with
                ``OpenTelemetryProvider``, the baggage current at the request
                goes with the kit's span, as its propagator writes it.
                ``False`` (the default) sends only the trace keys a caller
                writes itself.
            client_extensions: The MCP extensions the host has its client
                declare to the server, by identifier, with their settings
                (``capabilities.extensions``): a host that renders MCP Apps
                declares ``{"io.modelcontextprotocol/ui": {"mimeTypes":
                ["text/html;profile=mcp-app"]}}``, so a server offers its
                tools with a UI. Declare only what the host handles: the
                provider sends the declaration and does nothing else for it.
                ``None`` (the default) declares none of the host's. The
                provider declares ``io.modelcontextprotocol/tasks`` itself on
                a connection of MCP 2026-07-28: it follows the task a server
                gives for a tool call (:meth:`call_tool_result`).
            question_handler: Answers what a server of MCP 2026-07-28 asks
                before it gives a tool call's or a resource read's result
                (its elicitations): an async function taking an
                :class:`~roomkit.tools.MCPQuestion`, a form to fill in or a
                page to open, and returning an
                :class:`~roomkit.tools.MCPAnswer`. It runs in the call's task:
                :func:`~roomkit.tools.current_tool_call` says whose call it
                is, and a call cancelled cancels it. Its time is not counted
                in the call's ``timeout``, which bounds the server's, but it
                is in the channel's bounds for a tool (``tool_timeouts``, 30
                seconds by default) and for a turn's tools
                (``tool_loop_timeout_seconds``, 300): raise both for a tool
                that asks a person.
                An exception it raises fails the call. ``None`` (the default)
                declares to the server that no one answers; one that asks
                all the same fails the call.

        Returns:
            An MCPToolProvider instance (not yet connected).

        Raises:
            ValueError: *label* cannot name the server in an alias, *url*
                or *headers* cannot be sent as given, *protocol* is
                neither ``"auto"`` nor ``"legacy"``, or an extension's
                identifier is not ``<reverse-DNS prefix>/<name>`` or its
                settings not a JSON object.
        """
        return cls(
            url,
            transport=transport,
            tool_filter=tool_filter,
            headers=headers,
            discover=discover,
            label=label,
            connect_timeout=connect_timeout,
            protocol=protocol,
            propagate_trace_context=propagate_trace_context,
            client_extensions=client_extensions,
            question_handler=question_handler,
        )

    @classmethod
    def from_command(
        cls,
        command: str,
        args: Sequence[str] = (),
        *,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        tool_filter: Callable[[str], bool] | None = None,
        discover: bool = True,
        label: str | None = None,
        connect_timeout: float = _CONNECT_TIMEOUT,
        protocol: str = "auto",
        propagate_trace_context: bool = False,
        client_extensions: dict[str, dict[str, Any]] | None = None,
        question_handler: MCPQuestionHandler | None = None,
    ) -> MCPToolProvider:
        """Create an MCPToolProvider for a server started as a subprocess (stdio).

        Entering the provider starts ``command`` with ``args``; exiting stops it.

        Args:
            command: Executable of the MCP server (``"uvx"``, ``"npx"``, a path).
            args: Its arguments, passed as a list: no shell is involved.
            env: Extra environment variables for the server. The MCP SDK starts
                it with a minimal environment (``HOME``, ``PATH``, ``USER``…),
                not the whole of this process's: pass what the server needs,
                an API key say, here.
            cwd: Working directory of the server.
            tool_filter: Optional predicate to include only matching tool names.
            discover: List the server's tools on entry (the default); see
                :meth:`from_url`.
            label: The host's name for the server; see :meth:`from_url`.
            connect_timeout: The seconds entering may take: the server's
                start, the protocol's negotiation and the listing of its
                tools, a first start that fetches its package included. Past
                it the server is stopped and entering raises
                :class:`TimeoutError`.
            protocol: How the connection agrees on the MCP revision; see
                :meth:`from_url`.
            propagate_trace_context: Carry the trace context of the kit's
                current span on each request; see :meth:`from_url`.
            client_extensions: The MCP extensions the client declares; see
                :meth:`from_url`.
            question_handler: Answers what the server asks before it gives a
                result; see :meth:`from_url`.

        Returns:
            An MCPToolProvider instance (not yet connected).

        Raises:
            ValueError: *label* cannot name the server in an alias,
                *protocol* is neither ``"auto"`` nor ``"legacy"``, or
                *client_extensions* cannot be declared as given.
        """
        return cls(
            transport="stdio",
            command=command,
            args=args,
            env=env,
            cwd=cwd,
            tool_filter=tool_filter,
            discover=discover,
            label=label,
            connect_timeout=connect_timeout,
            protocol=protocol,
            propagate_trace_context=propagate_trace_context,
            client_extensions=client_extensions,
            question_handler=question_handler,
        )

    @property
    def _target(self) -> str:
        """The server, as logs name it: the command alone, as its args may hold secrets."""
        if self._transport == "stdio":
            return self._command or ""
        return self._url or ""

    @property
    def _named(self) -> str:
        """The server, as a person the host asks reads it: the host's name for
        it, or where it is reached. The URL's host alone, as its path and its
        query may hold secrets too."""
        if self._label is not None or self._transport == "stdio":
            return self._label or self._target
        return urlsplit(self._target).netloc

    async def __aenter__(self) -> MCPToolProvider:
        try:
            from mcp import Client
            from mcp.client.extension import advertise
        except ImportError:
            raise ImportError(
                "MCPToolProvider requires the 'mcp' package. "
                "Install it with: pip install roomkit[mcp]"
            ) from None
        if self._stack is not None:
            raise RuntimeError("MCPToolProvider is already connected; exit it before re-entering")

        # Everything entered goes on one stack, so a failure half-way (a server
        # that exits, a negotiation that errors) still closes what was opened:
        # for stdio, that is the server process.
        stack = AsyncExitStack()
        bound = asyncio.timeout(self._connect_timeout)
        try:
            async with bound:
                capture = WireCapture(
                    propagate_trace_context=self._propagate_trace_context,
                    # The SDK's stdio reader bounds no line (RFC §21.2).
                    message_limit=_MESSAGE_LIMIT if self._transport == "stdio" else None,
                    answers_questions=self._question_handler is not None,
                )
                streams = capture.streams(*await self._open_transport(stack))
                declared = [
                    advertise(identifier, copy.deepcopy(settings))
                    for identifier, settings in self._client_extensions.items()
                ]
                client = functools.partial(Client, extensions=declared or None)
                session, init = await self._negotiate(client, streams, stack, capture)
                self._modern = session.discover_result is not None
                self._freshness = ListingFreshness(
                    modern=self._modern,
                    announces=_announces_tool_changes(init),
                    target=self._target,
                )
                # Inside the try: a listing the catalogue cannot read releases
                # what was opened, the stdio server included (RFC §21.2).
                if self._discover:
                    await self._discover_tools(session, capture)
        except BaseException as exc:
            await stack.aclose()
            if isinstance(exc, TimeoutError) and bound.expired():
                raise TimeoutError(
                    f"MCP server {self._target} did not connect within {self._connect_timeout} s"
                ) from exc
            raise

        self._stack = stack
        self._session = session
        self._capture = capture
        self._tasks = Tasks(functools.partial(self._ask_of_a_task, session, capture))
        self._keep_handshake(init)
        self._connected = True
        logger.info(
            "Connected to MCP server %s (%s) — %s",
            self._target,
            self._transport,
            f"discovered {len(self._tools)} tools" if self._discover else "tools not listed",
        )
        return self

    async def _negotiate(
        self,
        client: Callable[..., Any],
        streams: tuple[Any, Any],
        stack: AsyncExitStack,
        capture: WireCapture,
    ) -> tuple[Any, dict[str, Any]]:
        """Agree on the protocol with the server over *streams*; return the
        session and the result the server agreed with, as it sent it (RFC
        §21.2).

        With ``protocol="auto"`` the provider probes ``server/discover`` and
        speaks MCP 2026-07-28 with a server that answers it with that
        revision; one that refuses the probe, leaves it unanswered within the
        SDK's own probe bound, or offers only earlier revisions, is reached
        through the ``initialize`` handshake (the SDK client's ``auto``
        mode). ``protocol="legacy"``, and the legacy HTTP+SSE transport,
        which 2026-07-28 does not define, go straight to the handshake. The
        SDK negotiates on a copy it can parse.
        """
        mode = "legacy" if self._transport == "sse" else self._protocol
        # The transport is open already, on *stack*: the client is handed its
        # streams, and lists through the session, off the wire, not its cache.
        connected = client(
            _opened(*streams), mode=mode, cache=None, message_handler=self._on_message
        )
        with capture.ticket(compatible_handshake, methods=_NEGOTIATION) as handshake:
            try:
                await stack.enter_async_context(connected)
            except BaseExceptionGroup as failures:
                # The client negotiates inside its session's task group: the
                # caller gets the failure (an MCPError, a closed connection),
                # not the group around it, as from a session entered alone.
                # Re-chained to its own cause, so what lies under survives.
                first = _leaf(failures)
                raise first from first.__cause__
        return connected.session, handshake.taken()

    async def _on_message(self, message: Any) -> None:
        """A server's ``notifications/tools/list_changed`` makes the listing
        held stale: on the connection (an earlier revision), or on the
        ``subscriptions/listen`` stream that asked for it (2026-07-28)."""
        from mcp.types import ToolListChangedNotification

        # On 2026-07-28 the listen stream counts its own announcements.
        if isinstance(message, ToolListChangedNotification) and not self._modern:
            self._freshness.changed()

    def _keep_handshake(self, init: dict[str, Any]) -> None:
        """Keep what the server's ``initialize`` or ``server/discover`` result
        says of it, as it sent it (RFC §21.2)."""
        self._server_extensions = server_extensions(init)
        instructions = init.get("instructions")
        self._instructions = instructions if isinstance(instructions, str) else None
        self._server_info = server_info(init)

    async def _discover_tools(self, session: Any, capture: WireCapture) -> None:
        """Read the server's whole tool listing into this provider, each page
        off the wire (:func:`_list_tools`)."""
        shown = _headed_listing if self._modern else _empty_listing
        ttls: list[int] = []
        announcements = self._freshness.announcements

        async def read(params: Any) -> dict[str, Any]:
            with capture.ticket(shown) as ticket:
                try:
                    await session.list_tools(params=params)
                except ValidationError:
                    # The SDK could not parse even the tools it was shown: it
                    # mirrors no header, and the provider reads the page.
                    if ticket.result is None:
                        raise
            page = ticket.taken()
            ttls.append(listing_ttl_ms(page))
            return page

        async def read_page(params: Any) -> dict[str, Any]:
            # Bounded by the connection's own deadline, which it never outlasts.
            return await self._within(read(params), None)

        self._keep_listing(await _list_tools(read_page, self._target))
        # A listing is as fresh as its least fresh page.
        self._freshness.listed(min(ttls, default=0), announcements)

    def _keep_listing(self, listed: Sequence[Any]) -> None:
        """Keep a listing: the catalogue keeps what the filter admits; the
        output schemas cover every listed tool, as a host calls tools the
        model never saw (an MCP App's app-only tool) and their results are
        checked all the same. On a 2026-07-28 connection, a tool whose
        ``x-mcp-header`` annotations are invalid is left out, as the
        protocol requires of a client."""
        if self._modern:
            listed = [tool for tool in listed if self._well_headed(tool)]
        self._apps_alone = _apps_alone(listed)
        self._catalogue(listed)
        self._output_schemas = {}
        self._schema_readings = {}
        for tool in listed:
            # A name listed twice keeps its first definition, schema included.
            if isinstance(schema := tool.output_schema, dict):
                self._output_schemas.setdefault(tool.name, schema)

    def _schema_reading(self, name: str, schema: dict[str, Any]) -> asyncio.Task[SchemaReading]:
        """Tool *name*'s output schema as read, once per listing (RFC §21.2),
        off the event loop: the reading the calls of the tool share. Only
        its verdict is kept, the schema read or found invalid: a reading
        that failed otherwise, or was cancelled, is tried again at the next
        call."""
        readings = self._schema_readings
        reading = readings.get(name)
        if reading is None:
            reading = asyncio.create_task(off_loop(read_schema, name, schema))
            reading.add_done_callback(functools.partial(_keep_verdict, readings, name))
            readings[name] = reading
        return reading

    async def _check_structured_content(
        self, name: str, schema: dict[str, Any], result: Any
    ) -> None:
        """Check *result* against tool *name*'s output schema, as
        :func:`check_structured_content` does, off the event loop: each step
        takes as long as the schema and the result make it, and every room
        of the kit goes on meanwhile (RMK-2387). The steps of every call
        take turns on one thread (:mod:`~roomkit.tools._mcp_check_thread`).

        A cancelled call ends at once. Neither step can be stopped: the
        reading goes on for the tool's next call, and the check runs to its
        end, its outcome dropped.
        """
        # Shielded: a call cancelled while the schema is read leaves the
        # reading to the calls that share it.
        reading = await asyncio.shield(self._schema_reading(name, schema))
        if result.structured_content is None or reading.invalid is not None:
            # Always raises, at once: there is nothing to validate, so no
            # turn on the thread to wait for.
            check_structured_content(name, schema, result, reading)
        else:
            await off_loop(check_structured_content, name, schema, result, reading)

    def _well_headed(self, tool: Any) -> bool:
        reason = _wrongly_headed(tool.input_schema)
        if reason is not None:
            logger.warning(
                "MCP tool %r of %s left out: invalid x-mcp-header (%s)",
                tool.name[:_NAME_LIMIT],
                self._target,
                reason,
            )
        return reason is None

    def _catalogue(self, listed: Sequence[Any]) -> None:
        """Keep the listed tools the filter admits and a provider accepts,
        :data:`_TOOL_LIMIT` at most, a name listed twice keeping its first
        definition: the ``_meta`` they were listed with and, for those a model
        may be offered (MCP Apps' ``ui.visibility``), their definitions and
        names. A tool its app alone calls is the host's to relay, never the
        model's."""
        tools: list[AITool] = []
        kept: set[str] = set()
        meta_by_name: dict[str, dict[str, Any]] = {}
        for tool in listed:
            if self._tool_filter and not self._tool_filter(tool.name):
                continue
            if len(kept) == _TOOL_LIMIT:
                logger.warning(
                    "MCP server %s lists more tools than the %d kept", self._target, _TOOL_LIMIT
                )
                break
            if tool.name in kept:
                # One tool per name (RFC §21.1): the first definition stands.
                logger.warning(
                    "MCP tool %r of %s skipped: its name is listed already",
                    tool.name[:_NAME_LIMIT],
                    self._target,
                )
                continue
            ai_tool = _definition(tool, self._target)
            if ai_tool is None:
                continue
            kept.add(ai_tool.name)
            meta = getattr(tool, "meta", None)
            if surfaced_to_model(meta):
                tools.append(ai_tool)
            if isinstance(meta, dict):
                meta_by_name[tool.name] = meta
        self._tools = tools
        self._tool_set = {tool.name for tool in tools}
        self._tool_meta = meta_by_name

    async def _open_transport(self, stack: AsyncExitStack) -> tuple[Any, Any]:
        """Open this provider's MCP transport on *stack*; return its two streams."""
        if self._transport == "stdio":
            from mcp.client.stdio import StdioServerParameters, stdio_client

            params = StdioServerParameters(
                command=self._command or "",
                args=self._args,
                env=self._env,
                cwd=self._cwd,
            )
            read, write = await stack.enter_async_context(stdio_client(params))
            return read, write
        if self._transport == "sse":
            from mcp.client.sse import sse_client

            client = sse_client(
                self._url or "", headers=self._headers, httpx_client_factory=_http_client
            )
            read, write = await stack.enter_async_context(client)
            return read, write
        from mcp.client.streamable_http import streamable_http_client

        # The SDK leaves a client it is handed open: the stack closes it.
        http = await stack.enter_async_context(_streamable_http_client(self._headers))
        client = streamable_http_client(
            self._url or "", http_client=http, max_sse_event_size=_MESSAGE_LIMIT
        )
        read, write = await stack.enter_async_context(client)
        return read, write

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self._connected = False
        try:
            # First: the server is told on the connection that closes.
            if self._tasks is not None:
                await self._tasks.close()
            await self._freshness.close()
        finally:
            # Closed whatever the stream's end raises: a cancelled caller's
            # connection, and its server, end all the same.
            self._session = None
            self._capture = None
            stack, self._stack = self._stack, None
            if stack is not None:
                await stack.__aexit__(exc_type, exc_val, exc_tb)

    @property
    def connected(self) -> bool:
        """Whether the provider holds a live connection: entered, not yet exited."""
        return self._connected

    def _ensure_connected(self, session: Any = None) -> None:
        """Raise unless the provider is connected, by *session* where one is
        given: a provider closed and entered again has another."""
        if not self._connected or (session is not None and session is not self._session):
            raise RuntimeError(
                "MCPToolProvider is not connected. Use 'async with' to connect first."
            )

    async def _within[T](self, work: Coroutine[Any, Any, T], timeout: float | None) -> T:
        """*work*'s result, the caller waiting *timeout* seconds at most
        (``None``: no bound of its own, the caller's own deadline is the
        bound), and never past it (RFC §21.2, §21.6).

        A call cut short is cancelled and left to end on its own: the SDK
        tells the server with ``notifications/cancelled`` and waits up to five
        seconds for a writer that may be stuck, which the caller does not
        wait for. The provider holds the call until it ends.
        """
        if timeout is not None and timeout <= 0:
            # No time at all: the call is never started, so nothing is sent.
            work.close()
            raise TimeoutError
        task = asyncio.ensure_future(work)
        try:
            done, _ = await asyncio.wait({task}, timeout=timeout)
        except BaseException:
            self._abandon(task)
            raise
        if task not in done:
            self._abandon(task)
            raise TimeoutError
        return task.result()

    def _abandon(self, task: asyncio.Task[Any]) -> None:
        task.cancel()
        self._abandoned.add(task)
        task.add_done_callback(self._abandoned.discard)
        task.add_done_callback(_retrieved)

    def _wire(self) -> WireCapture:
        """The capture of the live connection's streams."""
        self._ensure_connected()
        if self._capture is None:
            raise RuntimeError("MCPToolProvider has no transport: connect it with 'async with'")
        return self._capture

    def get_tools(self) -> list[AITool]:
        """Return discovered tools as RoomKit AITool instances: those a model
        may be offered, not a tool an MCP App alone calls (a
        ``_meta.ui.visibility`` naming no ``"model"``)."""
        self._ensure_connected()
        return list(self._tools)

    async def current_tools(self) -> list[AITool]:
        """The tools a model may be offered now, as :meth:`get_tools` gives
        them, the server's listing taken again first when the one held is
        stale (RFC §21.2): the :class:`~roomkit.tools.ToolSource` a channel
        reads at the start of each turn.

        A listing is stale once a change the server announced arrived
        (``notifications/tools/list_changed``), one arriving while it was
        read included, or, on MCP 2026-07-28, once its ``ttlMs`` elapsed. A
        ``ttlMs`` of 0 makes it stale as soon as it is taken, unless the
        provider was listening for the server's announcements when it took
        it and still is: with a server that declares ``tools.listChanged``
        it opens a ``subscriptions/listen`` stream at its first read, which
        therefore lists once more (the listing taken at connect came before
        the stream), then lists again on an announcement alone. A stream
        lost is opened again at the next read, which lists again; a stream
        the server refuses, ends, leaves unacknowledged within
        ``connect_timeout`` or acknowledges without the tools' changes is
        not asked for again, the listing then read by its time. On an
        earlier revision a listing stays as taken until the server
        announces a change. A listing taken again is bounded by
        ``connect_timeout``; one that fails keeps the tools held, with a
        warning, and is tried again at the next read. With
        ``discover=False`` there are none.
        """
        self._ensure_connected()
        if not self._discover:
            return []
        async with self._relisting:
            await self._freshness.listen(self._session, self._connect_timeout)
            if self._freshness.stale():
                await self._list_again()
        return list(self._tools)

    async def _list_again(self) -> None:
        """Take the server's listing again, keeping the one held when it fails."""
        try:
            async with asyncio.timeout(self._connect_timeout):
                await self._discover_tools(self._session, self._wire())
        except Exception as error:
            # Whatever the server did, the turn goes on with the listing held:
            # MCP lets a client serve a stale response when a re-fetch fails.
            logger.warning(
                "MCP server %s: listing its tools again failed (%s: %s); keeping the %d held",
                self._target,
                type(error).__name__,
                error,
                len(self._tools),
            )

    def get_tools_as_dicts(self) -> list[dict[str, Any]]:
        """Return discovered tools as plain dicts (for binding metadata)."""
        self._ensure_connected()
        return [t.model_dump() for t in self._tools]

    @property
    def tool_names(self) -> list[str]:
        """Return the names of the discovered tools a model may be offered,
        those of :meth:`get_tools`."""
        self._ensure_connected()
        return [t.name for t in self._tools]

    def tool_meta(self) -> dict[str, dict[str, Any]]:
        """The ``_meta`` each discovered tool was listed with, by tool name.

        Read from the listing made at connection, so no second ``tools/list``:
        an MCP App's ``ui`` (``resourceUri``, ``csp``, ``visibility``) among
        the rest. A tool the app alone calls (a ``ui.visibility`` naming no
        ``"model"``) is here although no model is offered it, so the host can
        tell which tools the app's frame may call. A tool listed without
        ``_meta``, or not discovered (``tool_filter``, a name no provider
        accepts, ``discover=False``), is absent.
        """
        self._ensure_connected()
        return copy.deepcopy(self._tool_meta)

    async def read_resource(
        self, uri: str, *, timeout: float = _DEFAULT_CALL_TIMEOUT
    ) -> dict[str, Any]:
        """The server's ``resources/read`` result for *uri* (an MCP App's HTML,
        say), as it sent it: its ``contents`` in order, each with its ``uri``
        and its ``text`` or ``blob``, extension fields and explicit nulls
        included (RFC §21.2). *uri*, and each content's, is normalized
        (``https://EXAMPLE.com/a b`` reads ``https://example.com/a%20b``).

        A server of MCP 2026-07-28 that asks something first is answered as in
        :meth:`call_tool_result`.

        Raises:
            pydantic.ValidationError: *uri* is not an absolute URI, or the
                result is not a resource read's.
            MCPError: The server refused the read (an unknown resource).
            TimeoutError: No answer within *timeout* seconds.
            RuntimeError: The server asks what the host does not answer.
        """
        self._ensure_connected()
        sent = resource_uri(uri)

        async def read(retry: Retry) -> dict[str, Any] | InputRequired:
            # The SDK reads an empty read in place of the server's result,
            # which RoomKit checks itself (roomkit-rs gives rmcp the same).
            # The provider may have closed while the host was asked.
            with self._wire().ticket(_empty_read) as ticket:
                await self._session.read_resource(
                    sent, input_responses=retry.answers, request_state=retry.state
                )
            result = ticket.taken()
            return (self._modern and input_required(result)) or resource_result(result)

        return await self._settled(read, Subject(resource=sent), ServerTime(timeout))

    async def _settled[T](
        self,
        send: Callable[[Retry], Coroutine[Any, Any, T | InputRequired]],
        subject: Subject,
        time: ServerTime,
    ) -> T:
        """The result of the request *send* makes for *subject*, made again as
        long as the server asks something first (:class:`Questions`), each
        time within :meth:`_within`."""
        return await self._questions.settled(
            lambda retry, left: self._within(send(retry), left), subject, time
        )

    @property
    def _questions(self) -> Questions:
        """Who asks, and who answers."""
        return Questions(self._named, self._question_handler)

    @property
    def server_extensions(self) -> dict[str, dict[str, Any]]:
        """The extensions the server declared when it connected, by identifier,
        with their settings (``io.modelcontextprotocol/skills`` among them);
        empty for a server that declared none (RFC §21.2)."""
        self._ensure_connected()
        return copy.deepcopy(self._server_extensions)

    @property
    def instructions(self) -> str | None:
        """What the server published, when it connected, on how to use its
        tools (the ``instructions`` of its discovery or handshake result);
        ``None`` when it published nothing (RFC §21.2).

        The server's text, as it sent it: hand it to a channel's
        ``server_instructions``, which sets it apart and bounds it, rather than
        into a prompt directly.
        """
        self._ensure_connected()
        return self._instructions

    @property
    def server_info(self) -> dict[str, Any]:
        """What the server said of itself when it connected (``name``,
        ``version``...: its handshake's ``serverInfo``, or the
        ``io.modelcontextprotocol/serverInfo`` of its discovery's ``_meta``),
        as it sent it (RFC §21.2).

        The server's own words, not a name for it: a host names a server by a
        label of its own (``server_instructions``, ``add_mcp_server``).
        """
        self._ensure_connected()
        return copy.deepcopy(self._server_info)

    async def request(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout: float = _DEFAULT_CALL_TIMEOUT,
    ) -> dict[str, Any]:
        """Send *method*, a request the SDK does not model (``skills/list``,
        say), with *params* as written, and return its result as the server
        sent it, but for its members sent as ``null`` (RFC §21.2).

        No parameters, or an empty set, go out as no ``params`` member; an
        empty or ``None`` ``_meta`` as none (RK-21.2-046).

        Raises:
            pydantic.ValidationError: The ``_meta`` of *params*, or of the
                result, is not an object.
            MCPError: The server answered with an error.
            TimeoutError: No answer within *timeout* seconds.
        """
        capture = self._wire()
        sent = _host_request(method, host_params(params))
        meta = (params or {}).get("_meta")
        return await self._within(_asked(self._session, capture, sent, meta), timeout)

    async def call_tool_result(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        timeout: float = _DEFAULT_CALL_TIMEOUT,
    ) -> Any:
        """Call the tool and return its result, the SDK's ``CallToolResult``:
        what the SDK models of the server's result, without extension fields.

        A failure is the result's ``isError``, not an exception: :meth:`call_tool`
        renders it into its error envelope, the tool handler raises it
        (:class:`~roomkit.core.exceptions.ToolFailedError`). For a
        host relaying the result (an MCP App's frame calling its server).
        A successful result's ``structuredContent`` is also published to the
        tool call in progress, when there is one (the model's own calls).

        Like :meth:`call_tool`, it calls any tool the server has: ``tool_filter``
        shapes what discovery offers a model, not what the host may call (an
        app-only tool the frame calls, say). The host authorizes the call.

        A successful result of a tool listed with an output schema is checked
        against it, and one that breaks it raises ``RuntimeError``, as the MCP
        SDK does. A tool the listing did not name is called as it is: no call
        lists the server's tools (RFC §21.2).

        A server of MCP 2026-07-28 may ask something before it gives the
        result: the provider's ``question_handler`` answers, and the call is
        made again with its answers, ten times at most. *timeout* bounds the
        server's time, from the call or from the last answer, not the
        handler's. ``RuntimeError`` when the provider has no handler, when the
        server asks for anything but a form or a page, asks on after the
        tenth time, or when a form's answer breaks its schema: it is not sent.

        Such a server may also give a task for the call: the call goes on until
        the task ends, the server asked where it stands at the interval it
        gives, and returns the result the task ends with. *timeout* covers it:
        give more to a tool that takes long. A question of the task goes to
        ``question_handler`` too. ``MCPError`` when the task failed,
        ``RuntimeError`` when the server cancelled it. A call that ends before
        its task (*timeout*, a cancelled caller, a question not answered) has
        the server told to cancel it.
        """
        result = await self._called_tool(name, arguments, ServerTime(timeout))
        if not result.is_error:
            if (schema := self._output_schemas.get(name)) is not None:
                await self._check_structured_content(name, schema, result)
            _publish_structured_content(result)
        return result

    async def _called_tool(self, name: str, arguments: dict[str, Any], time: ServerTime) -> Any:
        """What the server answers at last to a call of *name*: what it asks
        first answered, the task it gives followed to its end."""
        self._ensure_connected()
        from mcp.types import CallToolRequest, CallToolRequestParams, CallToolResult

        # Sent as a request: ``ClientSession.call_tool`` lists every tool to
        # check a name its listing lacks, on every call of that name.
        async def call(retry: Retry) -> Any:
            self._ensure_connected()  # It may have closed while the host was asked.
            tasks = self._tasks
            params = CallToolRequestParams(
                name=name,
                arguments=arguments,
                input_responses=retry.answers,
                request_state=retry.state,
            )
            sent = self._session.send_request(CallToolRequest(params=params), CallToolResult)
            if not self._modern:
                return await sent
            with self._wire().ticket(_called) as ticket:
                result = await sent
            taken = ticket.taken()
            return input_required(taken) or (tasks and tasks.given(taken)) or result

        subject = Subject(tool=name)
        answered = await self._settled(call, subject, time)
        if not isinstance(answered, TaskGiven):
            return answered
        return await answered.tasks.ended(answered, self._questions, subject, time)

    async def _ask_of_a_task(
        self, session: Any, capture: WireCapture, method: str, params: dict[str, Any], time: float
    ) -> dict[str, Any]:
        """The server's answer to *method*, a request about a task it runs for
        a call of *session*, within *time* seconds."""
        if method != "tasks/cancel":  # Sent while the provider closes, too.
            self._ensure_connected(session)
        sent = _host_request(method, params)
        return await self._within(_asked(session, capture, sent, None), time)

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        timeout: float = _DEFAULT_CALL_TIMEOUT,
    ) -> str:
        """Call a tool on the MCP server and return the result as a string.

        Args:
            name: Tool name.
            arguments: Tool arguments dict.
            timeout: Maximum seconds to wait for a response.

        Returns:
            Result string. Single TextContent → plain text; multi-part → JSON array;
            error results → ``{"error": "..."}``. A text resource reads as its
            text; an image, audio, a blob resource or a resource link reads as
            a one-line note, ``[image content (image/png) not shown to the
            model]``, never its base64.

        The error envelope is this method's contract and does not change. A tool
        loop reads :meth:`as_tool_handler` instead, which raises
        :class:`~roomkit.core.exceptions.ToolFailedError` so the outcome does
        not have to be recognised in the body.
        """
        result = await self.call_tool_result(name, arguments, timeout=timeout)
        if result.is_error:
            return json.dumps({"error": error_text(result)})
        return text_body(result)

    def _admitted_here(self, tool: str) -> bool:
        """Whether the turn's policy lets *tool*, called by its bare name, run
        on this labelled server: false when the policy names the server to keep
        it out through its alias ``mcp__<label>__<tool>``, so the next handler
        of the chain takes the call (RFC §21.1, §21.2)."""
        return turn_admits_alias(f"mcp__{self._label}__{tool}")

    def as_tool_handler(self, *, gate_discovery: bool = True) -> ToolHandler:
        """Return a ToolHandler suitable for ``AIChannel(tool_handler=...)``.

        A tool that is not from this MCP server raises
        :class:`~roomkit.core.exceptions.UnservedToolCallError`, which hands
        the call to the next handler of a ``compose_tool_handlers`` chain and
        reads as served by nothing on a channel (RFC §21.4).

        The handler has no bound of its own: a channel bounds each call
        (``tool_timeouts``, 30 seconds by default for an ``AIChannel``). Code
        that calls it outside a channel bounds it itself.

        An MCP alias ``mcp__<server>__<tool>`` runs ``<tool>``. A provider
        given a ``label`` serves only the aliases naming that server: one
        naming another raises ``UnservedToolCallError`` either way, so the
        next handler of the chain takes it. A provider without a label serves
        an alias whatever server it names, so a policy that names a server
        (``deny=["mcp__b__*"]``) cannot hold a call to it. A labelled
        provider serves a bare name (``delete_records``) unless the turn's
        tool policy names its server to keep it out, through a deny pattern
        covering its alias (``mcp__<label>__delete_records``) or allow
        patterns naming aliases none of which covers it: it then raises
        ``UnservedToolCallError``, so a bare name runs on the first server of
        the chain the policy admits, and on none when it keeps each out.

        ``gate_discovery=False`` forwards every name to the server instead. A
        gateway that routes by name prefix and authenticates the caller per
        call serves tools this connection never listed — a server whose
        ``tools/list`` answers only behind the caller's own credential, say —
        and a host with its own allow-list in front has already decided what
        the model may call. Such a handler raises ``UnservedToolCallError``
        only for an alias naming another server than its label, and for a
        tool listed for its MCP App alone, so it sits last in a
        ``compose_tool_handlers`` chain: nothing after it would be reached for
        any other name.
        A provider connected with ``discover=False`` discovered nothing, so
        its gated handler serves no name: every call raises
        ``UnservedToolCallError``.

        Neither handler serves a tool the listing gave its MCP App alone (a
        ``_meta.ui.visibility`` naming no ``"model"``), whatever
        ``tool_filter`` says: it raises ``UnservedToolCallError``. The host
        relays the app's calls with :meth:`call_tool_result`.

        A tool whose result says ``isError`` raises
        :class:`~roomkit.core.exceptions.ToolFailedError` either way: the tool
        ran and failed, so the tool loop marks the call failed (not refused)
        and hands the server's message to the model unchanged.

        A result that carries an image (PNG, JPEG, GIF or WebP, with a payload
        that decodes) comes back as content parts
        (:class:`~roomkit.providers.ai.base.AITextPart` and
        :class:`~roomkit.providers.ai.base.AIImagePart`), so the model sees the
        image; any other result is the string :meth:`call_tool` returns. Binary
        content the model cannot take (another image format, audio, a blob
        resource) becomes a one-line note rather than its base64. Such a
        result keeps its texts within 100,000 characters in all, the text past
        the bound cut with a note when the note fits, and at most four of its
        images within 5 MiB of data URL in all, each image past either a note
        that counts as a text.
        """
        self._ensure_connected()

        async def _handler(name: str, arguments: dict[str, Any]) -> ToolResult:
            # An MCP alias (``mcp__<server>__<tool>``, from a prompt's naming)
            # runs the tool it names; the gate judged both names. A labelled
            # provider is that one server only.
            server = alias_server(name)
            if server is not None and self._label is not None and server != self._label:
                raise UnservedToolCallError(f"tool {name!r} names another server")
            lookup = served_tool_name(name)
            if lookup in self._apps_alone and lookup not in self._tool_set:
                raise UnservedToolCallError(f"tool {name!r} is its MCP App's alone")
            if gate_discovery and lookup not in self._tool_set:
                raise UnservedToolCallError(f"tool {name!r} is not served here")
            if server is None and self._label is not None and not self._admitted_here(lookup):
                raise UnservedToolCallError(f"tool {name!r} is refused on this server")
            # No bound of its own: the channel's for this tool is the one the
            # host sets, shorter or longer (RFC §21.6).
            result = await self.call_tool_result(lookup, arguments, timeout=math.inf)
            if result.is_error:
                # The tool ran and failed (MCP ``isError``); say so instead of
                # returning a body the loop would have to recognise, and keep
                # the server's words: they are what the model is meant to read.
                raise ToolFailedError(error_text(result))
            return handler_result(result, lookup)

        return _handler
