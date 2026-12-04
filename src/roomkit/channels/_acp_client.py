"""Internal ACP SDK loading, connection lifecycle, callback adapter, and turn state."""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

from roomkit._version import __version__
from roomkit.core._turn_scope import current_turn_id
from roomkit.models.streaming import StreamDelta

if TYPE_CHECKING:
    from roomkit.channels.acp_transport import ACPTransport
    from roomkit.tools.external import ExternalToolHandler

logger = logging.getLogger("roomkit.channels.acp")

_STABLE_PROTOCOL_VERSION = 1


@dataclass(frozen=True, slots=True)
class _SDK:
    acp: ModuleType
    schema: ModuleType
    task: ModuleType
    router: ModuleType
    version: str


@dataclass(slots=True)
class _ToolState:
    tool_id: str
    name: str = "tool"
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_output: Any = None
    content: Any = None
    started_at: float = field(default_factory=time.monotonic)
    started: bool = False
    finished: bool = False
    asked: bool = False
    """The agent asked RoomKit's permission for the call: a request still
    pending announces the call for the turn's cut (RFC §9.3)."""
    decided: bool = False
    """RoomKit decided the agent's permission request for the call."""
    refused: bool = False
    """RoomKit refused the agent's permission request for the call."""
    rejected: bool = False
    """RoomKit answered the agent's permission request with a rejection: it
    refused the call, or its handler raised deciding it."""
    refusal: str | None = None
    """What the refusal said, as the external tool handler gave it."""
    refusal_detail: str | None = None
    """What failed, when that refusal came from a failure (a hook that failed
    closed), for the observers only."""
    failure: str | None = None
    """What failed when the external tool handler raised deciding the
    permission: a call that did not run is reported failed, by the channel,
    with it; one the agent ran anyway carries it as its rejection's detail."""
    failure_error: str | None = None
    """That failure as the AI door words it for a model: the tool failed and
    the failure's class, never its message."""
    channel_refused: bool = False
    """The channel, not the handler, refused the permission: the handler
    approved with an input or a result ACP cannot apply."""


@dataclass(slots=True)
class _TurnDone:
    error: BaseException | None = None


@dataclass(slots=True)
class _TurnState:
    room_id: str
    turn_id: str | None = field(default_factory=current_turn_id)
    """The turn of the turn backend this one runs under (RFC §10.6), which a
    steering ``Cancel`` addresses; ``None`` outside one."""
    scope: contextvars.Context = field(default_factory=contextvars.copy_context)
    """The context the turn was registered in, its prompt's: the agent's
    updates and permission requests for its session run in a copy of it, under
    the turn they belong to (its outlet, its host, its room's hooks)."""
    activity_seen: bool = False
    """Any update or permission request rules out a pre-execution refusal."""
    queue: asyncio.Queue[StreamDelta | _TurnDone] = field(default_factory=asyncio.Queue)
    tools: dict[str, _ToolState] = field(default_factory=dict)
    thinking_open: bool = False
    runner: asyncio.Task[Any] | None = None
    preparing: bool = False
    """The runner opens or rebuilds the turn's session: no prompt went out yet."""
    # The request opened with its sender's label: once the agent accepts it,
    # the room's session labels every later request (RFC §6.4).
    labelled: bool = False
    # The prompt carried the channel's instructions: once the agent accepts
    # it, the room's session keeps them (RFC §6.4).
    instructed: bool = False
    cancel_requested: bool = False
    cancelled_again: asyncio.Event = field(default_factory=asyncio.Event)
    """Set by a cancel that finds the preparing turn already cancelled: it
    ends the turn's wait for the close of the session the first one cut, even
    when the runner took both as one ``CancelledError`` or had finished."""
    started_at: float = field(default_factory=time.monotonic)
    segments: list[list[str]] = field(default_factory=list)
    """What the agent said this turn, the chunks of each stretch between tool calls.

    The queue hands each chunk to the consumer and forgets it, so the turn
    would otherwise end with no idea what it produced. A tool call closes the
    current stretch — the boundary ``segment_stream`` persists a MESSAGE on —
    and the chunks after it open the next. Chunks, joined once at the report:
    a coding agent streams whole files, and growing one string per chunk
    would copy the stretch on every one of them.
    """

    thinking: list[str] = field(default_factory=list)
    """The agent's thought chunks this turn, joined once at the report."""

    tokens: dict[str, int] = field(default_factory=dict)
    """Token counters the agent returned when the prompt ended."""

    context: dict[str, Any] = field(default_factory=dict)
    """Last context-window occupancy and running cost the agent announced."""

    usage_metadata: dict[str, Any] = field(default_factory=dict)
    """Snapshots of the source identities, independent of room/channel identity."""

    usage_finalized: bool = False
    """The runner sealed its observations; later notifications stay ephemeral."""

    completed: bool = False
    """Whether the turn reached its terminal item without an error.

    A stream closed from the outside never gets there: the agent is cancelled
    and its text is not delivered, so that turn is not a response.
    """


def _load_sdk() -> _SDK:
    """Load the optional official ACP SDK with an actionable error."""
    try:
        import acp
        import acp.router
        import acp.schema
        import acp.task
    except ImportError as exc:
        raise ImportError(
            "ACPChannel requires the official Agent Client Protocol SDK. "
            "Install it with `pip install roomkit[acp]`."
        ) from exc

    try:
        sdk_version = metadata.version("agent-client-protocol")
    except metadata.PackageNotFoundError:
        sdk_version = "unknown"
    return _SDK(acp=acp, schema=acp.schema, task=acp.task, router=acp.router, version=sdk_version)


_CANCEL_REQUEST = "$/cancel_request"


async def _ignore_cancel_request(params: Any) -> None:
    request_id = params.get("requestId") if isinstance(params, Mapping) else None
    logger.debug("Ignoring the ACP agent's %s for request %r", _CANCEL_REQUEST, request_id)


def _route_cancel_requests(sdk: _SDK, connection: Any) -> None:
    """Take the agent's ``$/cancel_request`` on *connection* without an error.

    ACP lets a peer ignore the notification, the request it names still
    answered; RoomKit does: the external tool handler keeps deciding a
    permission request the agent withdraws, and its decision is the answer.
    The SDK's client router does not route the method, and logs
    an ERROR with a traceback for each one; it offers no public way to add a
    route, so the route is added to the router of a connection the SDK built.
    """
    router = getattr(getattr(connection, "_conn", None), "_handler", None)
    if isinstance(router, sdk.router.MessageRouter):
        router.add_route(
            sdk.router.Route(
                method=_CANCEL_REQUEST, func=_ignore_cancel_request, kind="notification"
            )
        )


def _new_message_queue(sdk: _SDK) -> Any:
    """Return the SDK notification queue, or ``None`` when the SDK has none.

    SDK releases before 0.12.1 route notifications through a message queue
    the channel joins before draining a turn. 0.12.1 removed it: the receive
    loop creates each notification's task itself, in wire order, and
    ``ClientSideConnection.prompt`` waits for the session's in-flight
    updates before it returns.
    """
    queue_type = getattr(sdk.task, "InMemoryMessageQueue", None)
    return queue_type() if queue_type is not None else None


def _absolute_path(value: str | Path, *, field_name: str) -> str:
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{field_name} must be an absolute path")
    return str(path)


def _option_kind(option: Any) -> str:
    kind = getattr(option, "kind", "")
    return str(getattr(kind, "value", kind))


def _model_dump(value: Any) -> Any:
    dump = getattr(value, "model_dump", None)
    if dump is not None:
        return dump(mode="json", by_alias=True, exclude_none=True)
    if isinstance(value, Mapping):
        return {str(key): _model_dump(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_model_dump(item) for item in value]
    return value


def _closes_sessions(response: Any) -> bool:
    """Whether the agent that sent this ``initialize`` response takes ``session/close``.

    ``session/close`` is optional in ACP: an agent announces it in
    ``agentCapabilities.sessionCapabilities.close``, and an absent or null
    field means it does not. A response object with no ``agent_capabilities``
    attribute at all is a transport answering ``initialize`` itself rather
    than an agent's reply: it keeps being asked, as it always was.
    """
    if not hasattr(response, "agent_capabilities"):
        return True
    sessions = getattr(response.agent_capabilities, "session_capabilities", None)
    return getattr(sessions, "close", None) is not None


def _config_values(options: Any) -> dict[str, str | bool]:
    """Map ACP session config options onto ``{config_id: current value}``.

    Agents expose their tunables through this one list — ``model``, ``mode``,
    ``effort``, vendor-specific switches — as select (str) or boolean
    options. Dumps use camelCase aliases, so ``currentValue`` is the key;
    the snake_case spelling is tolerated for hand-built payloads.
    """
    values: dict[str, str | bool] = {}
    dumped = _model_dump(options)
    if not isinstance(dumped, list):
        return values
    for option in dumped:
        if not isinstance(option, Mapping):
            continue
        config_id = option.get("id")
        value = option.get("currentValue", option.get("current_value"))
        if isinstance(config_id, str) and config_id and isinstance(value, (str, bool)):
            values[config_id] = value
    return values


def _config_labels(options: Any) -> dict[str, str]:
    """Map config options onto ``{config_id: display name of current value}``.

    Values are identifiers, and an agent's default entry can be as opaque as
    ``"default"`` while its name reads ``"Default (recommended)"`` — a status
    bar wants the name. Options come flat or in groups; both are searched.
    Config ids without a matching entry are left out rather than guessed.
    """
    labels: dict[str, str] = {}
    dumped = _model_dump(options)
    if not isinstance(dumped, list):
        return labels
    for option in dumped:
        if not isinstance(option, Mapping):
            continue
        config_id = option.get("id")
        current = option.get("currentValue", option.get("current_value"))
        if not isinstance(config_id, str) or not isinstance(current, str):
            continue
        name = _entry_name(option.get("options"), current)
        if name:
            labels[config_id] = name
    return labels


def _entry_name(entries: Any, value: str) -> str | None:
    if not isinstance(entries, list):
        return None
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        if entry.get("value") == value:
            name = entry.get("name")
            return name if isinstance(name, str) and name else None
        nested = _entry_name(entry.get("options"), value)  # a select group
        if nested:
            return nested
    return None


def _result_text(value: Any) -> str:
    value = _model_dump(value)
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)


class _ACPClient:
    """ACP callbacks invoked by the external agent."""

    def __init__(self, channel: Any) -> None:
        self._channel = channel
        self._session_update_tasks: dict[str, set[asyncio.Task[Any]]] = {}

    async def request_permission(
        self,
        session_id: str,
        tool_call: Any,
        options: list[Any],
        **kwargs: Any,
    ) -> Any:
        return await self._channel._for_session(
            session_id, self._channel._request_permission(session_id, tool_call, options)
        )

    async def session_update(
        self,
        session_id: str,
        update: Any,
        **kwargs: Any,
    ) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._session_update_tasks.setdefault(session_id, set()).add(task)
        try:
            await self._channel._for_session(
                session_id, self._channel._receive_update(session_id, update)
            )
        finally:
            if task is not None:
                tasks = self._session_update_tasks.get(session_id)
                if tasks is not None:
                    tasks.discard(task)
                    if not tasks:
                        self._session_update_tasks.pop(session_id, None)

    async def drain_session_updates(self, session_id: str) -> None:
        """Wait for already-dispatched updates for one session to finish."""
        # The SDK schedules notification handlers as tasks. Yield once so every
        # handler dispatched by the message queue can register itself above.
        await asyncio.sleep(0)
        while tasks := tuple(self._session_update_tasks.get(session_id, ())):
            await asyncio.gather(*tasks, return_exceptions=True)

    async def write_text_file(self, *args: Any, **kwargs: Any) -> Any:
        raise self._unsupported("fs/write_text_file")

    async def read_text_file(self, *args: Any, **kwargs: Any) -> Any:
        raise self._unsupported("fs/read_text_file")

    async def create_terminal(self, *args: Any, **kwargs: Any) -> Any:
        raise self._unsupported("terminal/create")

    async def terminal_output(self, *args: Any, **kwargs: Any) -> Any:
        raise self._unsupported("terminal/output")

    async def release_terminal(self, *args: Any, **kwargs: Any) -> Any:
        raise self._unsupported("terminal/release")

    async def wait_for_terminal_exit(self, *args: Any, **kwargs: Any) -> Any:
        raise self._unsupported("terminal/wait_for_exit")

    async def kill_terminal(self, *args: Any, **kwargs: Any) -> Any:
        raise self._unsupported("terminal/kill")

    async def create_elicitation(self, *args: Any, **kwargs: Any) -> Any:
        raise self._unsupported("session/request_input")

    async def complete_elicitation(self, *args: Any, **kwargs: Any) -> None:
        logger.debug("Ignoring unsupported ACP elicitation completion")

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        raise self._unsupported(f"_{method}")

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        logger.debug("Ignoring unsupported ACP extension notification: %s", method)

    def on_connect(self, conn: Any) -> None:
        """Connection callback required by the ACP client interface."""

    def _unsupported(self, method: str) -> Exception:
        return self._channel._sdk().acp.RequestError.method_not_found(method)


class ACPConnectionMixin:
    """Own the initialized ACP connection, whatever transport carries it."""

    channel_id: str
    _client: _ACPClient
    _transport: ACPTransport
    _authentication_method: str | None
    _external_tool_handler: ExternalToolHandler | None
    _loaded_sdk: _SDK | None
    _connection: Any
    _connection_generation: int
    _message_queue: Any
    _connect_lock: asyncio.Lock
    _sessions: dict[str, str]
    _session_rooms: dict[str, str]
    _turn_sessions: dict[str, str]
    _session_options: dict[str, list[Any]]
    _prompted_index: dict[str, int]
    _labelled_rooms: set[str]
    _instructed_rooms: set[str]
    _agent_info: dict[str, Any] | None
    _agent_closes_sessions: bool
    _handler_started: bool
    _closed: bool

    def _sdk(self) -> _SDK:
        if self._loaded_sdk is None:
            self._loaded_sdk = _load_sdk()
        return self._loaded_sdk

    async def _drain_session_updates(self, session_id: str) -> None:
        # Before SDK 0.12.1 a prompt response is resolved directly by the
        # receive loop, while preceding notifications are dispatched through
        # this queue. Joining it first guarantees those handlers exist before
        # the client awaits them. Without a queue (SDK 0.12.1) the SDK's own
        # prompt already waited for them, and this drain finds nothing left.
        if self._message_queue is not None:
            await self._message_queue.join()
        await self._client.drain_session_updates(session_id)

    async def _ensure_connection(self) -> Any:
        if self._closed:
            raise RuntimeError("ACPChannel is closed")
        if self._connection is not None and self._transport.is_alive():
            return self._connection

        async with self._connect_lock:
            if self._closed:
                raise RuntimeError("ACPChannel is closed")
            if self._connection is not None and self._transport.is_alive():
                return self._connection
            if self._connection is not None:
                # The agent behind the old connection is gone, and its
                # sessions with it — a reconnect never resumes them.
                await self._close_transport()
                self._sessions.clear()
                self._turn_sessions.clear()
                self._session_rooms.clear()
                self._session_options.clear()
                # Catch-up state belongs to the sessions that just died. The
                # replacement agent starts empty and must receive the visible
                # room history again on its first prompt.
                self._prompted_index.clear()
                self._labelled_rooms.clear()
                self._instructed_rooms.clear()

            sdk = self._sdk()
            if sdk.acp.PROTOCOL_VERSION != _STABLE_PROTOCOL_VERSION:
                raise RuntimeError(
                    "Unsupported ACP SDK protocol version "
                    f"{sdk.acp.PROTOCOL_VERSION}; RoomKit supports stable ACP v1"
                )

            self._message_queue = _new_message_queue(sdk)
            try:
                # Opened in a context of its own: the SDK's receive loop, started
                # here, would keep the opening turn's for the connection's life,
                # and run every room's updates under that one room's turn.
                connection = await asyncio.get_running_loop().create_task(
                    self._transport.open(self._client, queue=self._message_queue),
                    context=contextvars.Context(),
                )
                _route_cancel_requests(sdk, connection)
                response = await connection.initialize(
                    _STABLE_PROTOCOL_VERSION,
                    client_capabilities=sdk.schema.ClientCapabilities(
                        fs=sdk.schema.FileSystemCapabilities(
                            read_text_file=False,
                            write_text_file=False,
                        ),
                        terminal=False,
                    ),
                    client_info=sdk.schema.Implementation(
                        name="roomkit",
                        title="RoomKit",
                        version=__version__,
                    ),
                )
                if response.protocol_version != _STABLE_PROTOCOL_VERSION:
                    raise RuntimeError(
                        "ACP protocol negotiation failed: agent selected "
                        f"version {response.protocol_version}, expected "
                        f"{_STABLE_PROTOCOL_VERSION}"
                    )
                if self._authentication_method is not None:
                    await connection.authenticate(self._authentication_method)
                if self._external_tool_handler is not None and not self._handler_started:
                    await self._external_tool_handler.start()
                    self._handler_started = True
            except BaseException:
                # Covers a transport that never opened as well as a handshake
                # that failed on a live one: closing is defined to tolerate both.
                await self._close_transport()
                raise

            self._connection = connection
            self._connection_generation += 1
            agent_info = getattr(response, "agent_info", None)
            self._agent_info = _model_dump(agent_info) if agent_info is not None else None
            self._agent_closes_sessions = _closes_sessions(response)
            if not self._agent_closes_sessions:
                logger.info(
                    "ACP agent %s does not announce session/close: the sessions it opens stay "
                    "open until the connection closes (%s)",
                    (self._agent_info or {}).get("name", "?"),
                    self.channel_id,
                )
            return connection

    async def _close_transport(self) -> None:
        self._connection = None
        self._message_queue = None
        await self._transport.close()
