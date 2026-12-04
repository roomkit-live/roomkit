"""SourceOpsMixin — event-driven source management."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from roomkit.core.exceptions import SourceAlreadyAttachedError, SourceNotFoundError
from roomkit.core.mixins.helpers import HelpersMixin
from roomkit.core.task_utils import cancel_and_wait, start_named
from roomkit.sources.base import BaseSourceProvider, SourceStatus

if TYPE_CHECKING:
    from roomkit.models.delivery import InboundMessage, InboundResult
    from roomkit.sources.base import SourceHealth, SourceProvider


@runtime_checkable
class SourceOpsHost(Protocol):
    """Contract: capabilities a host class must provide for SourceOpsMixin.

    Attributes provided by the host's ``__init__``:
        _sources: Registry of attached source providers, keyed by channel ID.
        _source_tasks: Background tasks running each source's event loop.

    Methods provided by InboundMixin (or equivalent):
        process_inbound: Feed an inbound message into the framework pipeline.
    """

    _sources: dict[str, SourceProvider]
    _source_tasks: dict[str, asyncio.Task[None]]
    _closed: bool

    async def process_inbound(
        self,
        message: InboundMessage,
        *,
        room_id: str | None = None,
        defer_delivery: bool = False,
        organization_id: str | None = None,
    ) -> InboundResult: ...


class SourceOpsMixin(HelpersMixin):
    """Event-driven source attach / detach / health / list operations.

    Host contract: :class:`SourceOpsHost`.
    """

    _sources: dict[str, SourceProvider]
    _source_tasks: dict[str, asyncio.Task[None]]
    _closed: bool

    # Stub for cross-mixin call — implemented by InboundMixin in the MRO.
    async def process_inbound(
        self,
        message: InboundMessage,
        *,
        room_id: str | None = None,
        defer_delivery: bool = False,
        organization_id: str | None = None,
    ) -> InboundResult: ...

    async def attach_source(
        self,
        channel_id: str,
        source: SourceProvider,
        *,
        auto_restart: bool = True,
        restart_delay: float = 5.0,
        max_restart_delay: float = 300.0,
        max_restart_attempts: int | None = None,
        max_concurrent_emits: int | None = 10,
    ) -> None:
        """Attach an event-driven source to a channel.

        The source will start listening for messages and emit them into
        RoomKit's inbound pipeline via ``process_inbound()``.

        Framework events tell the source's life (RFC §8.2):
        ``source_attached`` once attached; ``source_connected`` each time a
        :class:`~roomkit.sources.base.BaseSourceProvider` becomes CONNECTED
        from another status while attached, after ``source_attached`` reached
        every handler (a source on the bare interface tells no connection,
        and one that reconnects without leaving CONNECTED is not announced
        again); ``source_error`` each time ``start()`` raises while the kit
        is open, and ``source_exhausted`` when the restarts are spent.
        ``source_disconnected`` follows ``source_detached`` at a detach or
        the kit's close, and is emitted alone when ``start()`` returns on
        its own once a connection was announced: the kit lets the source
        go. The loss of a connection while the source stays attached (it
        reconnects itself, or fails and is restarted) is not announced.

        Args:
            channel_id: The channel ID to associate with this source.
                Messages from this source will be tagged with this channel_id.
            source: The source provider instance to attach.
            auto_restart: If True (default), start the source again each time
                its ``start()`` raises, after the delay below. A ``start()``
                that returns ends the source, which is never restarted. Set to
                False for one-shot sources.
            restart_delay: Initial delay in seconds before restarting after
                failure. Doubles on each consecutive failure (exponential backoff).
            max_restart_delay: Maximum delay between restart attempts in seconds.
                Backoff is capped at this value. Defaults to 300 (5 minutes).
            max_restart_attempts: Maximum number of consecutive restart attempts
                before giving up. If None (default), retries indefinitely.
                When exhausted, emits ``source_exhausted`` framework event.
            max_concurrent_emits: Maximum number of concurrent ``emit()`` calls
                to prevent backpressure buildup. Defaults to 10. Set to None
                for unlimited concurrency (not recommended for high-volume sources).

        Raises:
            SourceAlreadyAttachedError: If a source is already attached to
                this channel_id.

        Example:
            from roomkit.sources import WhatsAppPersonalSourceProvider

            source = WhatsAppPersonalSourceProvider(db="wa-session.db")
            await kit.attach_source(
                "whatsapp-personal",
                source,
                max_restart_attempts=5,      # Give up after 5 failures
                max_concurrent_emits=20,     # Allow 20 concurrent messages
            )
        """
        if channel_id in self._sources:
            raise SourceAlreadyAttachedError(f"Source already attached to channel {channel_id}")

        logger = logging.getLogger("roomkit.sources")

        # Create emit callback with optional backpressure control
        if max_concurrent_emits is not None:
            semaphore = asyncio.Semaphore(max_concurrent_emits)

            async def emit(msg: InboundMessage) -> InboundResult:
                async with semaphore:
                    return await self.process_inbound(msg)
        else:

            async def emit(msg: InboundMessage) -> InboundResult:
                return await self.process_inbound(msg)

        self._sources[channel_id] = source
        announcer = self._announce_connections(channel_id, source)
        self._source_tasks[channel_id] = asyncio.create_task(
            self._run_source(
                channel_id,
                source,
                emit,
                auto_restart,
                restart_delay,
                max_restart_delay,
                max_restart_attempts,
                logger,
            ),
            name=f"source:{channel_id}",
        )

        # ``source_connected`` follows once the source connects
        # (:class:`_ConnectionAnnouncer`), and ``source_disconnected`` once
        # it ends on its own, never before this has reached every handler.
        try:
            await self._emit_framework_event(
                "source_attached",
                channel_id=channel_id,
                data={"source_name": source.name},
            )
        finally:
            if announcer is not None:
                announcer.attached.set()

    def _announce_connections(
        self, channel_id: str, source: SourceProvider
    ) -> _ConnectionAnnouncer | None:
        """Emit ``source_connected`` each time *source* becomes CONNECTED
        while attached to *channel_id* (RFC §8.2): a
        :class:`~roomkit.sources.base.BaseSourceProvider` tells its changes of
        status through ``_set_status``. A source on the bare interface tells
        none, and is never announced connected."""
        if not isinstance(source, BaseSourceProvider):
            return None
        announcer = _ConnectionAnnouncer(self, channel_id, source)
        source._watch_status(announcer)
        return announcer

    def _stop_announcing(self, source: SourceProvider) -> _ConnectionAnnouncer | None:
        """Stop listening to *source*, which left this kit, unless a kit it
        was attached to since listens to it now; the listener stopped, if any."""
        if not isinstance(source, BaseSourceProvider):
            return None
        listener = source._status_listener
        if not (isinstance(listener, _ConnectionAnnouncer) and listener.kit is self):
            return None
        source._watch_status(None)
        return listener

    async def detach_source(self, channel_id: str) -> None:
        """Detach and stop an event-driven source.

        Args:
            channel_id: The channel ID of the source to detach.

        Raises:
            SourceNotFoundError: If no source is attached to this channel_id.
        """
        await self._detach_source(channel_id)

    async def _detach_source(self, channel_id: str) -> None:
        """:meth:`detach_source`, also run by the kit's close, which refuses
        the call itself."""
        source = self._sources.pop(channel_id, None)
        task = self._source_tasks.pop(channel_id, None)
        if source is None:
            raise SourceNotFoundError(f"No source attached to channel {channel_id}")
        announcer = self._stop_announcing(source)
        if announcer is not None:
            # A connection not told yet is no news: the detach tells the end.
            announcer.dropped = True

        # The source stops first, then its runner task. A cut (the kit's
        # close once its grace ran out, RFC §12.10.4) stops waiting for
        # stop() and cuts it, and the runner task ends all the same: it is
        # the kit's own, and honours its cancellation.
        stopping = start_named(source.stop(), name=f"roomkit-source-stop-{channel_id}")
        try:
            await asyncio.wait({stopping})
        except asyncio.CancelledError:
            stopping.cancel()
            self._pending_hook_tasks.add(stopping)
            stopping.add_done_callback(self._pending_hook_tasks.discard)
            raise
        finally:
            await cancel_and_wait(task, log_errors_to=logging.getLogger("roomkit.sources"))
        stopping.result()

        # ``source_disconnected`` too: stopping the source ends its connection.
        await self._emit_framework_event(
            "source_detached",
            channel_id=channel_id,
            data={"source_name": source.name},
        )
        await self._emit_framework_event(
            "source_disconnected",
            channel_id=channel_id,
            data={"source_name": source.name},
        )

    async def _run_source(
        self,
        channel_id: str,
        source: SourceProvider,
        emit: Callable[[InboundMessage], Awaitable[InboundResult]],
        auto_restart: bool,
        restart_delay: float,
        max_restart_delay: float,
        max_restart_attempts: int | None,
        logger: logging.Logger,
    ) -> None:
        """Run a source with optional auto-restart on failure.

        Uses exponential backoff: delay doubles on each failure, capped at
        max_restart_delay. Delay resets after a successful start.
        """

        attempt = 0
        current_delay = restart_delay

        while True:
            try:
                logger.info("Starting source %s for channel %s", source.name, channel_id)
                await source.start(emit)
                # Clean exit - source stopped normally
                logger.info("Source %s stopped cleanly", source.name)
                self._let_ended_source_go(channel_id, source)
                break
            except asyncio.CancelledError:
                logger.debug("Source %s cancelled", source.name)
                raise
            except Exception as e:
                if self._closed:
                    # A closing kit refuses what the source sends, and
                    # restarts nothing (RFC §12.10.4).
                    logger.debug("Source %s ended as the kit closes: %s", source.name, e)
                    break
                attempt += 1
                logger.exception("Source %s failed (attempt %d): %s", source.name, attempt, e)
                await self._emit_framework_event(
                    "source_error",
                    channel_id=channel_id,
                    data={"source_name": source.name, "error": str(e), "attempt": attempt},
                )

                if not auto_restart:
                    raise

                # Check if max attempts exceeded
                if max_restart_attempts is not None and attempt >= max_restart_attempts:
                    logger.error(
                        "Source %s exhausted after %d attempts, giving up",
                        source.name,
                        attempt,
                    )
                    await self._emit_framework_event(
                        "source_exhausted",
                        channel_id=channel_id,
                        data={
                            "source_name": source.name,
                            "attempts": attempt,
                            "last_error": str(e),
                        },
                    )
                    break

                logger.info(
                    "Restarting source %s in %.1f seconds (attempt %d%s)",
                    source.name,
                    current_delay,
                    attempt,
                    f"/{max_restart_attempts}" if max_restart_attempts else "",
                )
                await asyncio.sleep(current_delay)
                if self._closed:
                    break

                # Exponential backoff: double delay, cap at max
                current_delay = min(current_delay * 2, max_restart_delay)

    def _let_ended_source_go(self, channel_id: str, source: SourceProvider) -> None:
        """*source*'s start() returned on its own: the kit lets it go, and
        announces it disconnected (RFC §8.2) as its running work, which the
        close waits for or cuts (RFC §12.10.4). A start() that a detach or the
        close ended is theirs to tell: they took the source back first."""
        if self._sources.get(channel_id) is not source:
            return
        del self._sources[channel_id]
        self._source_tasks.pop(channel_id, None)
        announcer = self._stop_announcing(source)
        if announcer is None:
            return  # never announced connected, so never disconnected
        task = start_named(
            self._announce_disconnection(channel_id, source, announcer),
            name=f"roomkit-source-disconnected-{channel_id}",
        )
        task.add_done_callback(self._pending_hook_tasks.discard)
        self._pending_hook_tasks.add(task)

    async def _announce_disconnection(
        self, channel_id: str, source: SourceProvider, announcer: _ConnectionAnnouncer
    ) -> None:
        """Emit ``source_disconnected`` after the news of *source*'s
        connections, and only if one was told: a source never announced
        connected is not announced disconnected."""
        if not await announcer.told():
            return
        await self._emit_framework_event(
            "source_disconnected",
            channel_id=channel_id,
            data={"source_name": source.name},
        )

    async def source_health(self, channel_id: str) -> SourceHealth | None:
        """Get health information for an attached source.

        Args:
            channel_id: The channel ID of the source.

        Returns:
            SourceHealth if a source is attached, None otherwise.
        """
        source = self._sources.get(channel_id)
        if source is None:
            return None
        return await source.healthcheck()

    def list_sources(self) -> dict[str, SourceStatus]:
        """List all attached sources and their status.

        Returns:
            Dict mapping channel_id to current SourceStatus.
        """
        return {cid: source.status for cid, source in self._sources.items()}


class _ConnectionAnnouncer:
    """Announces each connection of one source a kit attached (RFC §8.2): the
    listener of its changes of status, which emits ``source_connected`` on
    the kit's loop each time the source becomes CONNECTED, once the
    attachment's ``source_attached`` has reached every handler."""

    def __init__(self, kit: SourceOpsMixin, channel_id: str, source: SourceProvider) -> None:
        self.kit = kit
        self.attached = asyncio.Event()
        """Set once ``source_attached`` was emitted: a connection waits for it."""
        self.dropped = False
        """Set once the source's end is told, by a detach, the close or the
        source's own end: a connection not announced yet is no news then."""
        self._announced = False
        self._pending: set[asyncio.Task[None]] = set()
        self._channel_id = channel_id
        self._source = source
        self._loop = asyncio.get_running_loop()

    def __call__(self, status: SourceStatus) -> None:
        """The source's status became *status*. A source may tell it from
        a thread of its own: the announcement goes back to the kit's loop,
        news if it reaches the loop before the source's end is told."""
        if status is not SourceStatus.CONNECTED:
            return
        try:
            on_loop = asyncio.get_running_loop() is self._loop
        except RuntimeError:
            on_loop = False
        if on_loop:
            self._schedule()
            return
        with contextlib.suppress(RuntimeError):  # the kit's loop has closed
            self._loop.call_soon_threadsafe(self._schedule)

    def _schedule(self) -> None:
        """Start this connection's announcement, held as the kit's running
        work, which its close waits for or cuts (RFC §12.10.4)."""
        task = self._loop.create_task(
            self._announce(), name=f"roomkit-source-connected-{self._channel_id}"
        )
        for held in (self.kit._pending_hook_tasks, self._pending):
            task.add_done_callback(held.discard)
            held.add(task)

    async def _announce(self) -> None:
        await self.attached.wait()
        kit = self.kit
        if kit._closed or self.dropped:
            return  # the kit took the source back, or closes: no news of it
        self._announced = True
        await kit._emit_framework_event(
            "source_connected",
            channel_id=self._channel_id,
            data={"source_name": self._source.name},
        )

    async def told(self) -> bool:
        """Wait for the connections not announced yet; whether one was. A
        source that ended on its own is announced disconnected after them,
        and only then: a connection that reaches the loop later, told from
        a thread as the source ended or after, is no news."""
        if self._pending:
            await asyncio.wait(set(self._pending))
        self.dropped = True
        return self._announced
