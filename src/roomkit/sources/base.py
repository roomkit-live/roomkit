"""Base abstraction for event-driven message sources."""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum, unique
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from roomkit.models.delivery import InboundMessage, InboundResult

logger = logging.getLogger("roomkit.sources")


@unique
class SourceStatus(StrEnum):
    """Connection status for an event source."""

    STOPPED = "stopped"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"
    ERROR = "error"


class SourceHealth(BaseModel):
    """Health information for an event source."""

    status: SourceStatus = SourceStatus.STOPPED
    connected_at: datetime | None = None
    last_message_at: datetime | None = None
    messages_received: int = 0
    error: str | None = None
    metadata: dict[str, str] = Field(default_factory=dict)


# Type alias for the emit callback: an InboundResult whichever way the source
# is attached, the delivery's outcome in it for one attached with a delivery.
EmitCallback = Callable[["InboundMessage"], Awaitable["InboundResult"]]


@dataclass(frozen=True, slots=True)
class SourceDelivery:
    """Where and how an event a source emits is delivered (RFC §6.5, A source
    that delivers): to the agents of *room_id* as a reported event, never as
    anybody's words. The decision is the integrator's.

    Attach a source with one (``kit.attach_source(..., delivery=...)``) to
    deliver every event it emits alike, or with a :data:`SourceDecision`
    that answers each message with one, or with ``None`` to deliver nothing.
    """

    room_id: str
    """The room whose agents are told."""
    addressed_to: list[str] | None = None
    """The agents told (RFC §19.3): a text room's report needs one unless it
    is silent."""
    channel_id: str | None = None
    """The transport that carries it (RFC §22.1); the room's own when absent."""
    session_id: str | None = None
    """The exact realtime session on that transport (RFC §22.1)."""
    strategy: Any = None
    """When (RFC §22.2): a ``DeliveryStrategy`` or its name, the kit's when absent."""
    silent: bool = False
    """Shown to the room and told to no agent (RFC §10.1.2 rule 4): no agent
    reads it, and nothing is injected into a realtime session."""


SourceDecision = Callable[
    ["InboundMessage"], "SourceDelivery | None | Awaitable[SourceDelivery | None]"
]
"""The integrator's decision for each message a source emits: the delivery
for it, or ``None`` to deliver nothing (RFC §6.5). It reads what the message
carries (its report's kind and priority, its metadata, its content)."""


class SourceProvider(ABC):
    """Base class for event-driven message sources.

    A SourceProvider actively listens for inbound messages from an external
    system (WebSocket, NATS, SSE, WhatsApp via neonize, etc.) and emits them
    into RoomKit's inbound pipeline.

    Unlike webhook-based providers that receive HTTP POST requests, source
    providers maintain persistent connections and push messages as they arrive.

    Lifecycle:
        1. Create source instance with configuration
        2. Call `start(emit)` - source connects and begins listening
        3. Source calls `emit(message)` for each inbound message
        4. Call `stop()` to disconnect and cleanup

    Example:
        class MyWebSocketSource(SourceProvider):
            def __init__(self, url: str):
                self._url = url
                self._ws = None
                self._status = SourceStatus.STOPPED

            @property
            def name(self) -> str:
                return f"websocket:{self._url}"

            async def start(self, emit: EmitCallback) -> None:
                self._status = SourceStatus.CONNECTING
                async with websockets.connect(self._url) as ws:
                    self._ws = ws
                    self._status = SourceStatus.CONNECTED
                    async for message in ws:
                        inbound = self._parse(message)
                        await emit(inbound)

            async def stop(self) -> None:
                self._status = SourceStatus.STOPPED
                if self._ws:
                    await self._ws.close()
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for this source instance.

        Used for logging and framework events. Should be descriptive,
        e.g. "neonize:session.db" or "nats:events.inbound".
        """
        ...

    @abstractmethod
    async def start(self, emit: EmitCallback) -> None:
        """Start receiving messages and emit them via the callback.

        This method should:
        1. Establish connection to the external system
        2. Listen for incoming messages in a loop
        3. Parse each message into an InboundMessage
        4. Call `await emit(message)` for each message
        5. Handle reconnection internally if the connection drops

        The method should run until `stop()` is called or an unrecoverable
        error occurs. For recoverable errors (network issues), implement
        reconnection with backoff.

        To the kit the source is attached to, returning on its own ends the
        source: the kit lets it go, out of ``list_sources()``, announces it
        ``source_disconnected`` if it was announced connected, then
        ``source_detached``, and never starts it again. Raising is a
        failure: the kit announces the connection over, if one was
        announced, emits ``source_error`` and, with ``auto_restart``, calls
        ``start()`` again. A :class:`BaseSourceProvider` is then listed in
        ``ERROR``, the error's text as its ``error``, until its next run,
        unless the last status it reported during that run was ``ERROR``.

        Args:
            emit: Callback to emit messages into RoomKit. Returns InboundResult
                  indicating whether the message was processed or blocked.
        """
        ...

    @abstractmethod
    async def stop(self) -> None:
        """Stop receiving messages and release resources.

        This method should:
        1. Signal the start() loop to exit
        2. Close any open connections
        3. Cancel any pending tasks
        4. Release any held resources

        After stop() returns, start() should be safe to call again.
        """
        ...

    @property
    def status(self) -> SourceStatus:
        """Current connection status.

        Subclasses should override this to return the actual status.
        Default implementation returns STOPPED.
        """
        return SourceStatus.STOPPED

    async def healthcheck(self) -> SourceHealth:
        """Return health information for monitoring.

        Subclasses should override this to provide detailed health info
        including message counts, timestamps, and any error details.
        """
        return SourceHealth(status=self.status)


class BaseSourceProvider(SourceProvider):
    """Convenience base class with common source functionality.

    Provides:
    - Status tracking
    - Message counting
    - Timestamp tracking
    - Stop signal via asyncio.Event
    """

    _status: SourceStatus = SourceStatus.STOPPED
    _status_listener: Callable[[SourceStatus], None] | None = None
    """Who hears the statuses :meth:`_set_status` tells: the kit the source
    is attached to, which announces its connections (RFC §8.2)."""
    _status_reports: int = 0
    """How many statuses :meth:`_set_status` was told, changed or not: the
    kit reads whether a run that failed told its own ERROR (RMK-2474)."""

    def __init__(self) -> None:
        self._status = SourceStatus.STOPPED
        self._connected_at: datetime | None = None
        self._last_message_at: datetime | None = None
        self._messages_received: int = 0
        self._error: str | None = None
        self._stop_event = asyncio.Event()

    @property
    def status(self) -> SourceStatus:
        return self._status

    async def healthcheck(self) -> SourceHealth:
        return SourceHealth(
            status=self._status,
            connected_at=self._connected_at,
            last_message_at=self._last_message_at,
            messages_received=self._messages_received,
            error=self._error,
        )

    def _set_status(self, status: SourceStatus, error: str | None = None) -> None:
        """Update status and optionally set error message.

        A change of status, and each connection, is told to the kit the
        source is attached to, which emits ``source_connected`` each time
        the source connects and ``source_disconnected`` once it leaves
        CONNECTED: a CONNECTED told again is a new connection, after a
        failure of ``start()`` that left the status CONNECTED."""
        changed = status != self._status or status == SourceStatus.CONNECTED
        self._status_reports += 1
        self._status = status
        self._error = error
        if status == SourceStatus.CONNECTED:
            self._connected_at = datetime.now(UTC)
            self._error = None
        if changed and self._status_listener is not None:
            try:
                self._status_listener(status)
            except Exception:
                # The kit's news of a status, never a failure of the source.
                logger.exception("Telling a source's change of status to %s failed", status)

    def _watch_status(self, listener: Callable[[SourceStatus], None] | None) -> None:
        """Tell *listener* each change of status from now on, in place of
        the one before; ``None`` tells no one."""
        self._status_listener = listener

    def _record_message(self) -> None:
        """Record that a message was received."""
        self._messages_received += 1
        self._last_message_at = datetime.now(UTC)

    async def stop(self) -> None:
        """Signal the source to stop."""
        self._stop_event.set()
        self._status = SourceStatus.STOPPED

    def _should_stop(self) -> bool:
        """Check if stop has been requested."""
        return self._stop_event.is_set()

    def _reset_stop(self) -> None:
        """Reset stop signal for restart."""
        self._stop_event.clear()
