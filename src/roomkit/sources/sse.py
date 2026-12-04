"""Server-Sent Events (SSE) source for RoomKit."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterable, Callable

import httpx2

from roomkit.models.channel import RateLimit
from roomkit.models.delivery import InboundMessage
from roomkit.models.event import TextContent
from roomkit.providers._url_refusal import masking_url_refusal
from roomkit.sources.base import BaseSourceProvider, EmitCallback, SourceStatus
from roomkit.telemetry.redaction import safe_url

logger = logging.getLogger("roomkit.sources.sse")

# Type alias for event parser
SSEEventParser = Callable[[str, str, str | None], InboundMessage | None]


def default_json_parser(channel_id: str) -> SSEEventParser:
    """Create a default JSON event parser.

    Expects SSE data field to contain JSON:
    {
        "sender_id": "user123",
        "text": "Hello world",
        "external_id": "msg-456",  # optional
        "metadata": {}             # optional
    }

    Args:
        channel_id: Channel ID to use for parsed messages.

    Returns:
        A parser function that converts SSE events to InboundMessage.
    """

    def parser(event: str, data: str, event_id: str | None) -> InboundMessage | None:
        # Skip non-message events (e.g., heartbeats, pings)
        if event not in ("message", "msg", "chat", ""):
            logger.debug("Skipping event type: %s", event)
            return None

        try:
            payload = json.loads(data)

            if not isinstance(payload, dict):
                return None
            if "sender_id" not in payload:
                return None

            return InboundMessage(
                channel_id=channel_id,
                sender_id=payload["sender_id"],
                content=TextContent(body=payload.get("text", "")),
                external_id=payload.get("external_id") or event_id,
                metadata=payload.get("metadata", {}),
            )
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            logger.debug("Failed to parse SSE data: %s", e)
            return None

    return parser


def _accept(response: httpx2.Response) -> None:
    """Refuse an answer that is no event stream, as httpx2 does at the
    first read, but before the source calls itself connected: a refused
    answer is a failed attempt, never announced to the kit as a connection.

    A stream is read off a 200 alone, as a browser's EventSource does; the
    status is told first, so a 401 reads as one. The URL stays out of the
    message, which the source's health and the kit's ``source_error`` carry.
    """
    if response.status_code != 200:
        raise httpx2.SSEError(
            f"Expected response with status 200, got {response.status_code}.",
            request=response.request,
        )
    content_type = response.headers.get("content-type", "").partition(";")[0].strip()
    if content_type.lower() != "text/event-stream":
        raise httpx2.SSEError(
            f"Expected response with content type 'text/event-stream', got {content_type!r}.",
            request=response.request,
        )


class _Reconnection:
    """The waits of an SSE source before it connects again, as a browser's
    EventSource waits (RMK-2450): after a stream the server ended, the
    stream's ``retry:`` once one was sent, no shorter than the first
    backoff; else, and after an error, a backoff that doubles from a
    second up to the cap, and starts over when an event arrives."""

    def __init__(self, cap: float) -> None:
        # A second, or less if the cap is: the cap bounds every backoff.
        self._first = self._next = min(1.0, cap)
        self._cap = cap
        self._retry: float | None = None

    def heard(self, event: httpx2.ServerSentEvent) -> None:
        """An event arrived: the backoff starts over, and the ``retry:`` it
        carries, in milliseconds, is the wait after a stream ends; one past
        what a float holds is none, as one that is no number."""
        self._next = self._first
        if event.retry is not None and event.retry >= 0:
            with contextlib.suppress(OverflowError):
                self._retry = event.retry / 1000

    def after_error(self) -> float:
        """The wait after an error: the backoff, which doubles for the next."""
        wait, self._next = self._next, min(self._next * 2, self._cap)
        return wait

    def after_end(self) -> float:
        """The wait after a stream the server ended: its ``retry:``, or the
        backoff, as after an error. A ``retry:`` under the first backoff
        waits the first backoff: a server asking for ``retry: 0`` is not
        asked again in a tight loop either."""
        if self._retry is None:
            return self.after_error()
        return max(self._retry, self._first)


class SSESource(BaseSourceProvider):
    """Server-Sent Events (SSE) source for receiving messages.

    Connects to an SSE endpoint and emits parsed events into RoomKit.
    With ``reconnect`` it connects again itself, after an error and after
    a stream the server ended, resuming from :attr:`last_event_id`, once
    its wait has passed, as a browser's EventSource waits.
    Without it, an error raises out of :meth:`start`, which the kit's
    ``auto_restart`` calls again (resuming the same way), and a stream the
    server ended returns from it: the source's end, never restarted.

    Example:
        from roomkit import RoomKit
        from roomkit.sources import SSESource

        # Simple usage with default JSON parser
        source = SSESource(
            url="https://api.example.com/events",
            channel_id="sse-events",
        )
        await kit.attach_source("sse-events", source)

        # With authentication
        source = SSESource(
            url="https://api.example.com/events",
            channel_id="sse-events",
            headers={"Authorization": "Bearer token123"},
        )

        # Custom parser for non-JSON events
        def my_parser(event: str, data: str, event_id: str | None) -> InboundMessage | None:
            if event != "chat":
                return None
            return InboundMessage(
                channel_id="custom",
                sender_id="sse-chat",
                content=TextContent(body=data),
                external_id=event_id,
            )

        source = SSESource(
            url="https://stream.example.com/chat",
            channel_id="custom",
            parser=my_parser,
        )
    """

    def __init__(
        self,
        url: str,
        channel_id: str,
        *,
        parser: SSEEventParser | None = None,
        headers: dict[str, str] | None = None,
        params: dict[str, str] | None = None,
        timeout: float = 30.0,
        connect_timeout: float = 5.0,
        last_event_id: str | None = None,
        reconnect: bool = False,
        max_reconnect_backoff: float = 30.0,
        rate_limit: RateLimit | None = None,
    ) -> None:
        """Initialize SSE source.

        Args:
            url: SSE endpoint URL.
            channel_id: Channel ID for emitted messages.
            parser: Function to parse SSE events into InboundMessage.
                Receives (event_type, data, event_id) and returns InboundMessage or None.
                If None, uses default JSON parser.
            headers: HTTP headers for the request (e.g., Authorization).
            params: Query parameters for the URL.
            timeout: Write and pool timeout in seconds. The read side is left
                unbounded so the stream survives idle periods between events.
            connect_timeout: TCP connect timeout in seconds, apart from ``timeout``.
            last_event_id: Resume from this event ID (sent as Last-Event-ID header).
            reconnect: Connect again after an error, with exponential backoff,
                and after a stream the server ended, once the stream's
                ``retry:`` delay has passed, or the backoff if it sent none.
                An event starts the backoff over. When enabled,
                ``Last-Event-ID`` is sent on reconnection for resumption.
            max_reconnect_backoff: Maximum backoff between reconnect attempts in
                seconds, the first one included. A stream's ``retry:`` is
                waited as it was sent, no shorter than the first backoff.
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
        self._params = params or {}
        self._reconnect = reconnect
        self._max_reconnect_backoff = max_reconnect_backoff
        self._timeout = timeout
        self._connect_timeout = connect_timeout
        self._last_event_id = last_event_id
        self._waits = _Reconnection(max_reconnect_backoff)
        self._client: httpx2.AsyncClient | None = None
        self._rate_limit = rate_limit
        if rate_limit is not None:
            from roomkit.core.rate_limiter import TokenBucketRateLimiter

            self._rate_limiter: TokenBucketRateLimiter | None = TokenBucketRateLimiter()
        else:
            self._rate_limiter = None

    @property
    def name(self) -> str:
        return f"sse:{safe_url(self._url)}"

    async def start(self, emit: EmitCallback) -> None:
        """Connect and start receiving SSE events.

        Returns when the stream ends and ``reconnect`` is off, or once
        :meth:`stop` has closed the connection, with the status ``STOPPED``:
        a stop is no error and is never followed by a reconnection.
        """
        self._reset_stop()
        self._set_status(SourceStatus.CONNECTING)

        waits = self._waits = _Reconnection(self._max_reconnect_backoff)
        while not self._should_stop():
            try:
                await self._read_stream(emit)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                if self._should_stop():
                    # stop() closed the connection under the read.
                    break
                self._set_status(SourceStatus.ERROR, str(e))
                if not self._reconnect:
                    raise
                wait = waits.after_error()
                logger.warning("SSE connection lost (%s), reconnecting in %.1fs", e, wait)
            else:
                if self._should_stop() or not self._reconnect:
                    break
                # The server ended the stream: a server that ends each one at
                # once is not asked again in a tight loop (RMK-2450).
                self._set_status(SourceStatus.RECONNECTING)
                wait = waits.after_end()
                logger.info("SSE stream ended, reconnecting in %.1fs", wait)
            await self._wait_to_reconnect(wait)

        # A stop may have raced the connection's own CONNECTED; a stream
        # that ended without reconnect is no longer connected either.
        self._set_status(SourceStatus.STOPPED)

    async def _read_stream(self, emit: EmitCallback) -> None:
        """Open one stream and read it until it ends."""
        try:
            async with self._connection_client() as client:
                self._client = client

                # No bound on an event's size: httpx2's default refuses
                # one over 1 MiB, which httpx-sse never did.
                async with client.sse(
                    self._url,
                    headers=self._request_headers(),
                    params=self._params,
                    max_event_size=None,
                ) as event_source:
                    _accept(event_source.response)
                    self._set_status(SourceStatus.CONNECTED)
                    logger.info("Connected to SSE endpoint: %s", safe_url(self._url))
                    await self._receive_loop(event_source, emit)
        finally:
            self._client = None

    def _connection_client(self) -> httpx2.AsyncClient:
        """The client for one connection. ``read=None`` keeps the stream open
        through idle periods between events; the connect is bounded on its
        own so a dead host is given up on in seconds, not after ``timeout``."""
        timeout = httpx2.Timeout(self._timeout, connect=self._connect_timeout, read=None)
        return masking_url_refusal(lambda: httpx2.AsyncClient(timeout=timeout))

    def _request_headers(self) -> httpx2.Headers:
        """The caller's headers, with Last-Event-ID for resumption. The
        stream is asked for events whatever the caller's headers say, as
        httpx-sse did; httpx2's own defaults yield to the caller's. Each
        header set here replaces the caller's of any case."""
        headers = httpx2.Headers(self._headers)
        headers["Accept"] = "text/event-stream"
        headers["Cache-Control"] = "no-store"
        if self._last_event_id:
            headers["Last-Event-ID"] = self._last_event_id
        return headers

    async def _wait_to_reconnect(self, seconds: float) -> None:
        """Wait *seconds* before connecting again, or until :meth:`stop`."""
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._stop_event.wait(), seconds)
        if not self._should_stop():
            self._set_status(SourceStatus.CONNECTING)

    async def _receive_loop(
        self, event_source: AsyncIterable[httpx2.ServerSentEvent], emit: EmitCallback
    ) -> None:
        """Main receive loop - reads SSE events and emits them."""
        async for sse in event_source:
            if self._should_stop():
                break
            self._waits.heard(sse)

            # Track last event ID for potential reconnection
            if sse.id:
                self._last_event_id = sse.id

            # Parse the event
            message = self._parser(sse.event, sse.data, sse.id)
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
                    logger.debug("Message blocked: %s", result.reason)

    async def stop(self) -> None:
        """Stop receiving and close the connection.

        Closing the client ends the read :meth:`start` is waiting on, so it
        returns at once, however quiet the stream.
        """
        await super().stop()
        client = self._client
        if client is not None:
            await client.aclose()
        logger.info("SSE source stopped")

    @property
    def last_event_id(self) -> str | None:
        """Get the last received event ID for resumption."""
        return self._last_event_id
