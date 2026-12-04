"""WebSocket event source for RoomKit."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from roomkit.models.channel import RateLimit
from roomkit.models.delivery import InboundMessage
from roomkit.models.event import TextContent
from roomkit.providers._url_refusal import masking_url_refusal_on_entry
from roomkit.sources.base import BaseSourceProvider, EmitCallback, SourceStatus
from roomkit.telemetry.redaction import safe_url

# Optional dependency. The type checker reads the real names — annotations here
# are strings under `from __future__ import annotations`, and a `None` fallback
# would otherwise make `ClientConnection` mean `ClientConnection | None` at every
# use site. Runtime keeps the fallback, and HAS_WEBSOCKETS reports which branch ran.
if TYPE_CHECKING:
    import websockets
    from websockets import ClientConnection
else:
    try:
        import websockets
        from websockets import ClientConnection
    except ImportError:
        websockets = None
        ClientConnection = None

HAS_WEBSOCKETS = websockets is not None

logger = logging.getLogger("roomkit.sources.websocket")

# Type alias for message parser
MessageParser = Callable[[str | bytes], InboundMessage | None]


def default_json_parser(channel_id: str) -> MessageParser:
    """Create a default JSON message parser.

    Expects messages in format:
    {
        "sender_id": "user123",
        "text": "Hello world",
        "external_id": "msg-456",  # optional
        "metadata": {}             # optional
    }

    Args:
        channel_id: Channel ID to use for parsed messages.

    Returns:
        A parser function that converts JSON to InboundMessage.
    """

    def parser(raw: str | bytes) -> InboundMessage | None:
        try:
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")

            data = json.loads(raw)

            # Skip non-message events (e.g., pings, acks)
            if not isinstance(data, dict):
                return None
            if "sender_id" not in data:
                return None

            return InboundMessage(
                channel_id=channel_id,
                sender_id=data["sender_id"],
                content=TextContent(body=data.get("text", "")),
                external_id=data.get("external_id"),
                metadata=data.get("metadata", {}),
            )
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            logger.debug("Failed to parse message: %s", e)
            return None

    return parser


class WebSocketSource(BaseSourceProvider):
    """WebSocket client source for receiving messages.

    Connects to a WebSocket server and emits parsed messages into RoomKit.
    Handles reconnection automatically when the connection drops.

    Example:
        from roomkit import RoomKit
        from roomkit.sources import WebSocketSource

        # Simple usage with default JSON parser
        source = WebSocketSource(
            url="wss://chat.example.com/events",
            channel_id="websocket-chat",
        )
        await kit.attach_source("websocket-chat", source)

        # Custom parser for non-JSON messages
        def my_parser(raw: str) -> InboundMessage | None:
            parts = raw.split("|")
            if len(parts) < 2:
                return None
            return InboundMessage(
                channel_id="custom",
                sender_id=parts[0],
                content=TextContent(body=parts[1]),
            )

        source = WebSocketSource(
            url="wss://custom.example.com/stream",
            channel_id="custom",
            parser=my_parser,
        )
    """

    def __init__(
        self,
        url: str,
        channel_id: str,
        *,
        parser: MessageParser | None = None,
        headers: dict[str, str] | None = None,
        subprotocols: list[str] | None = None,
        ping_interval: float | None = 20.0,
        ping_timeout: float | None = 20.0,
        close_timeout: float = 10.0,
        max_size: int = 2**20,  # 1 MB
        origin: str | None = None,
        reconnect: bool = False,
        max_reconnect_backoff: float = 30.0,
        rate_limit: RateLimit | None = None,
    ) -> None:
        """Initialize WebSocket source.

        Args:
            url: WebSocket URL to connect to (ws:// or wss://).
            channel_id: Channel ID for emitted messages.
            parser: Function to parse raw messages into InboundMessage.
                If None, uses default JSON parser.
            headers: Additional HTTP headers for the connection.
            subprotocols: WebSocket subprotocols to request.
            ping_interval: Interval between ping frames in seconds.
                Set to None to disable pings.
            ping_timeout: Timeout for pong response in seconds.
            close_timeout: Timeout for close handshake in seconds.
            max_size: Maximum message size in bytes.
            origin: Origin header value.
            reconnect: Automatically reconnect with exponential backoff on errors.
            max_reconnect_backoff: Maximum backoff between reconnect attempts in
                seconds, the first one included.
            rate_limit: Optional rate limit to drop excess messages before emitting.

        Raises:
            ValueError: ``max_reconnect_backoff`` is not above zero: the source
                would reconnect without waiting.
        """
        if not max_reconnect_backoff > 0:
            raise ValueError(
                f"max_reconnect_backoff must be above zero, got {max_reconnect_backoff!r}"
            )
        super().__init__()
        self._url = url
        self._channel_id = channel_id
        self._parser = parser or default_json_parser(channel_id)
        self._headers = headers or {}
        self._subprotocols = subprotocols
        self._reconnect = reconnect
        self._max_reconnect_backoff = max_reconnect_backoff
        self._ping_interval = ping_interval
        self._ping_timeout = ping_timeout
        self._close_timeout = close_timeout
        self._max_size = max_size
        self._origin = origin
        self._ws: ClientConnection | None = None
        self._opening: asyncio.Timeout | None = None
        self._rate_limit = rate_limit
        if rate_limit is not None:
            from roomkit.core.rate_limiter import TokenBucketRateLimiter

            self._rate_limiter: TokenBucketRateLimiter | None = TokenBucketRateLimiter()
        else:
            self._rate_limiter = None

    @property
    def name(self) -> str:
        return f"websocket:{safe_url(self._url)}"

    async def start(self, emit: EmitCallback) -> None:
        """Connect and start receiving messages.

        With ``reconnect``, a connection that fails or ends is opened again
        after a wait that doubles from a second, or from
        ``max_reconnect_backoff`` when it is less, up to
        ``max_reconnect_backoff``, and starts over once a connection is
        accepted. Returns once :meth:`stop` was called, while the connection
        opens, while it is open or during a wait, with the status
        ``STOPPED``: a stop is no error, ends an opening at once, and is
        never followed by another attempt. Without ``reconnect``, raises the
        error that ended the connection, a close by the server included, for
        the kit's ``auto_restart`` to connect again.
        """
        if not HAS_WEBSOCKETS:
            raise ImportError(
                "websockets is required for WebSocketSource. "
                "Install it with: pip install roomkit[websocket]"
            )

        self._reset_stop()
        self._set_status(SourceStatus.CONNECTING)

        connect_kwargs = self._connect_kwargs()

        # A second, or less if the cap is: the cap bounds every wait.
        backoff = first_backoff = min(1.0, self._max_reconnect_backoff)
        while not self._should_stop():
            try:
                async with contextlib.AsyncExitStack() as connection:
                    ws = await self._open(connection, connect_kwargs)
                    if self._should_stop():
                        break  # stop() came as the connection opened
                    self._ws = ws
                    self._set_status(SourceStatus.CONNECTED)
                    logger.info("Connected to %s", safe_url(self._url))
                    backoff = first_backoff  # Reset on successful connection

                    await self._receive_loop(ws, emit)
                    # Normal exit from receive loop (stop signaled)
                    if self._should_stop() or not self._reconnect:
                        break

            except asyncio.CancelledError:
                raise
            except Exception as e:
                if self._should_stop():
                    # A failure once stopping is no error: stop() closed the
                    # connection, or cut its opening.
                    break
                self._set_status(SourceStatus.ERROR, str(e))
                if not self._reconnect:
                    raise
                backoff = await self._wait_to_reconnect(e, backoff)

        # stop() set STOPPED alone: the error of a failure before it goes.
        self._set_status(SourceStatus.STOPPED)

    async def _open(
        self, connection: contextlib.AsyncExitStack, connect_kwargs: dict[str, Any]
    ) -> ClientConnection:
        """Open a connection, its close left to *connection*. :meth:`stop`
        cuts the opening at once through its timeout, where websockets' own
        waits up to 10 s; the opening then raises ``TimeoutError``. It runs
        in start()'s own task: an open connection is CONNECTED before it is
        read, its news before its failure's."""
        try:
            async with asyncio.timeout(None) as self._opening:
                return await connection.enter_async_context(
                    masking_url_refusal_on_entry(websockets.connect(**connect_kwargs))
                )
        finally:
            self._opening = None

    def _connect_kwargs(self) -> dict[str, Any]:
        """The arguments of ``websockets.connect``: an optional one only when
        a value was given."""
        connect_kwargs: dict[str, Any] = {
            "uri": self._url,
            "ping_interval": self._ping_interval,
            "ping_timeout": self._ping_timeout,
            "close_timeout": self._close_timeout,
            "max_size": self._max_size,
        }
        if self._headers:
            connect_kwargs["additional_headers"] = self._headers
        if self._subprotocols is not None:
            connect_kwargs["subprotocols"] = self._subprotocols
        if self._origin is not None:
            connect_kwargs["origin"] = self._origin
        return connect_kwargs

    async def _wait_to_reconnect(self, error: Exception, backoff: float) -> float:
        """Wait *backoff* seconds before connecting again, or until
        :meth:`stop`, and return the next wait."""
        logger.warning("WebSocket connection lost (%s), reconnecting in %.1fs", error, backoff)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._stop_event.wait(), backoff)
        if not self._should_stop():
            self._set_status(SourceStatus.CONNECTING)
        return min(backoff * 2, self._max_reconnect_backoff)

    async def _receive_loop(
        self,
        ws: ClientConnection,
        emit: EmitCallback,
    ) -> None:
        """Main receive loop - reads messages and emits them."""
        while not self._should_stop():
            try:
                # Use wait_for to allow checking stop flag periodically
                raw = await asyncio.wait_for(ws.recv(), timeout=1.0)

                # Parse the message
                message = self._parser(raw)
                if message is not None:
                    if (
                        self._rate_limiter
                        and self._rate_limit
                        and not self._rate_limiter.acquire(self._channel_id, self._rate_limit)
                    ):
                        logger.debug("Message dropped: source rate limit exceeded")
                        continue
                    result = await emit(message)
                    self._record_message()

                    if result.blocked:
                        logger.debug(
                            "Message blocked: %s",
                            result.reason,
                        )

            except TimeoutError:
                # Normal timeout - check stop flag and continue
                continue
            except Exception:
                # Connection error or other issue
                if self._should_stop():
                    break
                raise

    async def stop(self) -> None:
        """Stop receiving and close the connection."""
        await super().stop()

        opening = self._opening
        if opening is not None and opening.when() is None:
            # Cut it now, once: websockets closes the socket it opened.
            opening.reschedule(asyncio.get_running_loop().time())
        if self._ws is not None:
            with contextlib.suppress(Exception):
                await self._ws.close()
            self._ws = None

        logger.info("WebSocket source stopped")

    async def send(self, message: str | bytes) -> None:
        """Send a message through the WebSocket connection.

        This allows bidirectional communication if needed.

        Args:
            message: Message to send (string or bytes).

        Raises:
            RuntimeError: If not connected.
        """
        if self._ws is None or self._status != SourceStatus.CONNECTED:
            raise RuntimeError("WebSocket not connected")

        await self._ws.send(message)
