"""SourceOpsMixin — event-driven source management."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from roomkit._media import text_form
from roomkit.core.exceptions import SourceAlreadyAttachedError, SourceNotFoundError
from roomkit.core.mixins.helpers import HelpersMixin
from roomkit.core.task_utils import Callers, cancel_and_wait, spared_by_close, start_named
from roomkit.models.delivery import DeliveryError, DeliveryOutcome, EventReport, InboundResult
from roomkit.sources.base import BaseSourceProvider, SourceDecision, SourceDelivery, SourceStatus

if TYPE_CHECKING:
    from roomkit.models.delivery import InboundMessage
    from roomkit.sources.base import SourceHealth, SourceProvider


@runtime_checkable
class SourceOpsHost(Protocol):
    """Contract: capabilities a host class must provide for SourceOpsMixin.

    Attributes provided by the host's ``__init__``:
        _sources: Registry of attached source providers, keyed by channel ID.
        _source_tasks: Background tasks running each source's event loop.
        _source_announcers: Each channel's announcer of a source's news and
            end (:class:`_ConnectionAnnouncer`): the attached source's, or,
            while its end is told, the source's last attached there.
        _unwinding_runs: By source object (its ``id``), its run a detach
            from that run's own code took back and could not end, until it
            ends: the source's next run starts after it.
        _shutdown_callers: The callers of the kit's ``close()``: a source's
            news waits for no news a ``close()`` is called from under.

    Methods provided by InboundMixin (or equivalent):
        process_inbound: Feed an inbound message into the framework pipeline.
    """

    _sources: dict[str, SourceProvider]
    _source_tasks: dict[str, asyncio.Task[None]]
    _source_announcers: dict[str, _ConnectionAnnouncer]
    _unwinding_runs: dict[int, asyncio.Task[None]]
    _shutdown_callers: Callers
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
    _source_announcers: dict[str, _ConnectionAnnouncer]
    _unwinding_runs: dict[int, asyncio.Task[None]]
    _shutdown_callers: Callers
    _closed: bool

    # Cross-mixin method — attribute annotation avoids MRO shadowing.
    deliver: Any  # DeliverMixin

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
        delivery: SourceDelivery | SourceDecision | None = None,
    ) -> None:
        """Attach an event-driven source to a channel.

        The source will start listening for messages and emit them into
        RoomKit's inbound pipeline via ``process_inbound()``.

        Framework events tell the source's life (RFC §8.2):
        ``source_attached`` once attached; ``source_connected`` each time a
        :class:`~roomkit.sources.base.BaseSourceProvider` tells it connected
        while attached, after ``source_attached`` reached every handler, and
        ``source_disconnected`` once that connection is over: the source
        tells another status, its ``start()`` raises or returns, or it is
        detached. Every ``source_connected`` is followed by one
        ``source_disconnected``, and only a connection announced is announced
        disconnected; a source on the bare interface tells no connection,
        and is announced neither way. ``source_error`` follows each time
        ``start()`` raises while the kit is open, and ``source_exhausted``
        when the restarts are spent. A detach, the kit's close included,
        ends the source, and so does a ``start()`` that returns on its own,
        which the kit lets go: ``source_disconnected``, if owed, then
        ``source_detached``, told after the news of the source being told,
        and, whatever the source, after ``source_attached`` reached every
        handler, unless the kit's ``close()`` is called from one of them.
        A source attached to a channel whose source before it is still
        being told its end is announced attached after that end, and this
        returns without waiting for it; one attached from a handler of that
        source's news, which its end waits for, is announced at once.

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
            max_restart_attempts: Maximum number of consecutive failures
                before giving up. If None (default), retries indefinitely.
                When exhausted, emits ``source_exhausted`` framework event.
                A failure after the source told it connected since its last
                start counts from one again, its delay from ``restart_delay``:
                a source on the bare interface tells no connection, and its
                failures count on.
            max_concurrent_emits: Maximum number of concurrent ``emit()`` calls
                to prevent backpressure buildup. Defaults to 10. Set to None
                for unlimited concurrency (not recommended for high-volume sources).
            delivery: For a source that carries nobody's words (a desktop
                notification, an alert, a status): each event it emits is
                delivered (:meth:`deliver`) as a reported event to the room's
                agents, never committed as a participant's message (RFC §6.5,
                A source that delivers). A
                :class:`~roomkit.sources.SourceDelivery` delivers every
                event alike; a function is called with each message and
                returns the delivery for it, or ``None`` to deliver nothing.
                The message's report is delivered, its ``source`` the
                source's ``name`` (a message with none: that source, no kind,
                ``normal``), its metadata with it. ``emit`` answers an
                ``InboundResult`` as for any source, ``blocked`` unless the
                delivery was sent or queued, the outcome under
                ``delivery_outcome``: ``blocked`` (``not_delivered``) when
                nothing was delivered, ``failed`` when the decision raised,
                neither ending the source. *channel_id* then names the source
                alone: no channel need be registered under it.

        Raises:
            SourceAlreadyAttachedError: If a source is already attached to
                this channel_id.

        Example:
            from pathlib import Path

            from roomkit.sources import WhatsAppPersonalSourceProvider
            from roomkit_providers.whatsapp.personal import WhatsAppDevice

            device = WhatsAppDevice(Path.home() / ".roomkit" / "whatsapp")
            source = WhatsAppPersonalSourceProvider(device)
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

        def detached() -> InboundResult:
            outcome = (
                DeliveryOutcome(status="blocked", reason="source_detached")
                if delivery is not None
                else None
            )
            return InboundResult(blocked=True, reason="source_detached", delivery_outcome=outcome)

        async def enter(msg: InboundMessage) -> InboundResult:
            if announcer.removed:
                return detached()
            if delivery is None:
                return await self.process_inbound(msg)
            return await self._deliver_from_source(channel_id, source, msg, delivery, announcer)

        # Create emit callback with optional backpressure control
        semaphore = (
            asyncio.Semaphore(max_concurrent_emits) if max_concurrent_emits is not None else None
        )
        if semaphore is not None:

            async def emit(msg: InboundMessage) -> InboundResult:
                if announcer.removed:
                    return detached()
                async with semaphore:
                    return await enter(msg)
        else:
            emit = enter

        before = self._source_announcers.get(channel_id)
        # A run of this same source a detach from its own code took back may
        # still be unwinding: this attachment's run starts once it ended,
        # and listens to the source from then on (RMK-2514).
        unwinding = self._unwinding_runs.get(id(source))
        self._sources[channel_id] = source
        announcer = self._announce_connections(
            channel_id,
            source,
            listens=unwinding is None,
            on_remove=semaphore.release if semaphore is not None else None,
        )
        restarts = _Restarts(restart_delay, max_restart_delay, max_restart_attempts)
        self._source_tasks[channel_id] = asyncio.create_task(
            self._run_source(
                channel_id, source, emit, announcer, auto_restart, restarts, logger, unwinding
            ),
            name=f"source:{channel_id}",
        )
        if before is None or not before.end_to_follow():
            await self._tell_attached(channel_id, source, announcer)
            return
        # The source attached here before is still ending: this attachment
        # is told after that end, from a task this call does not wait for.
        telling = start_named(
            self._tell_attached(channel_id, source, announcer, after=before),
            name=f"roomkit-source-attached-{channel_id}",
        )
        announcer.told_from(telling)
        telling.add_done_callback(self._pending_hook_tasks.discard)
        self._pending_hook_tasks.add(telling)

    async def _deliver_from_source(
        self,
        channel_id: str,
        source: SourceProvider,
        message: InboundMessage,
        delivery: SourceDelivery | SourceDecision,
        announcer: _ConnectionAnnouncer,
    ) -> InboundResult:
        """Deliver *message*, an event *source* emitted, as the integrator's
        *delivery* decides (RFC §6.5, A source that delivers): a reported
        event, its report's source the source's name, or nothing; answered as
        any emit is, the delivery's outcome in it."""
        outcome = await self._source_outcome(channel_id, source, message, delivery, announcer)
        sent = outcome.status in ("sent", "queued")
        return InboundResult(
            blocked=not sent,
            reason=None if sent else outcome.reason,
            delivery_outcome=outcome,
        )

    async def _source_outcome(
        self,
        channel_id: str,
        source: SourceProvider,
        message: InboundMessage,
        delivery: SourceDelivery | SourceDecision,
        announcer: _ConnectionAnnouncer,
    ) -> DeliveryOutcome:
        """The outcome of delivering *message* as *delivery* decides. A
        decision that raises is announced ``source_decision_failed`` (RFC
        §8.2): no room is known yet to tell, and the source runs on."""
        try:
            decided = delivery if isinstance(delivery, SourceDelivery) else delivery(message)
            if inspect.isawaitable(decided):
                decided = await decided
        except Exception as exc:
            logging.getLogger("roomkit.sources").warning(
                "Source %s: the delivery decision failed", source.name, exc_info=True
            )
            await self._emit_framework_event(
                "source_decision_failed",
                channel_id=channel_id,
                data={"source_name": source.name, "error": str(exc)},
            )
            return DeliveryOutcome(
                status="failed",
                reason="source_decision_failed",
                error=DeliveryError(code=type(exc).__name__, message=str(exc)),
            )
        if decided is None:
            return DeliveryOutcome(status="blocked", reason="not_delivered")
        if announcer.removed:
            return DeliveryOutcome(status="blocked", reason="source_detached")
        report = message.report or EventReport(source=source.name)
        return await self.deliver(
            decided.room_id,
            text_form(message.content),
            channel_id=decided.channel_id,
            strategy=decided.strategy,
            metadata=dict(message.metadata),
            addressed_to=decided.addressed_to,
            session_id=decided.session_id,
            report=report.model_copy(update={"source": source.name}),
            silent=decided.silent,
        )

    async def _tell_attached(
        self,
        channel_id: str,
        source: SourceProvider,
        announcer: _ConnectionAnnouncer,
        *,
        after: _ConnectionAnnouncer | None = None,
    ) -> None:
        """Emit ``source_attached`` for *source*, after the end of the
        source attached before it, whose announcer is *after*, if given
        (RFC §8.2). ``source_connected`` and ``source_disconnected`` follow
        as the source connects and its connection ends, and
        ``source_detached`` as it ends (:class:`_ConnectionAnnouncer`),
        never before this has reached every handler."""
        try:
            if after is not None:
                await after.after_end()
            await self._emit_framework_event(
                "source_attached",
                channel_id=channel_id,
                data={"source_name": source.name},
            )
        finally:
            announcer.attachment_told()

    def _announce_connections(
        self,
        channel_id: str,
        source: SourceProvider,
        *,
        listens: bool = True,
        on_remove: Callable[[], None] | None = None,
    ) -> _ConnectionAnnouncer:
        """The announcer of *source*, attached to *channel_id* by the
        current task: it emits ``source_connected`` and
        ``source_disconnected`` as the source connects and its connection
        ends (RFC §8.2), which a
        :class:`~roomkit.sources.base.BaseSourceProvider` tells through
        ``_set_status``. A source on the bare interface tells none, and is
        announced neither way; its end waits for its attachment all the
        same. Without *listens*, the source's run listens to it once it
        starts (:meth:`_after_its_last_run`)."""
        announcer = _ConnectionAnnouncer(self, channel_id, source, on_remove)
        self._source_announcers[channel_id] = announcer
        if listens and isinstance(source, BaseSourceProvider):
            source._watch_status(announcer)
        return announcer

    def _stop_announcing(self, channel_id: str, source: SourceProvider) -> _ConnectionAnnouncer:
        """Stop listening to *source*, which left *channel_id*, unless a kit
        it was attached to since listens to it now; its announcer, which
        tells its end, and which the channel keeps until it did."""
        announcer = self._source_announcers[channel_id]
        announcer.retire()
        if isinstance(source, BaseSourceProvider) and source._status_listener is announcer:
            source._watch_status(None)
        return announcer

    async def detach_source(self, channel_id: str) -> None:
        """Detach and stop an event-driven source.

        When it returns, the source is out of :meth:`list_sources` and
        stopped. Its end, ``source_disconnected`` if it was announced
        connected, then ``source_detached`` (RFC §8.2), is told after the
        news of the source being told, which the detach does not wait for:
        it may follow the return. A detach cut, or whose ``stop()`` raised,
        still tells it.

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
        announcer = self._stop_announcing(channel_id, source)
        announcer.drop()
        cut = False
        try:
            await self._stop_source(channel_id, source, task)
        except asyncio.CancelledError:
            cut = True
            raise
        finally:
            self._note_unwinding(source, task)
            # Told after the news being told, from a task the detach does not
            # wait for: a handler of that news may need what the detacher
            # holds, its room's lock or the app's own (RMK-2195).
            self._tell_end(channel_id, source, announcer, cut=cut)

    def _note_unwinding(self, source: SourceProvider, task: asyncio.Task[None] | None) -> None:
        """*source*'s run *task*, which a detach called from that run's own
        code could not end, ends on its own, its stop seen: the source's
        next run starts after it, so that the two never run at once on the
        one source (RMK-2514)."""
        if task is None or task.done():
            return
        key = id(source)
        self._unwinding_runs[key] = task

        def ended(done: asyncio.Task[None]) -> None:
            if self._unwinding_runs.get(key) is done:
                del self._unwinding_runs[key]

        task.add_done_callback(ended)

    async def _detach_source_as_kit_closes(self, channel_id: str) -> None:
        """The close's detach of the source on *channel_id*, unless the kit
        let it go since, its start() returned on its own: that source's end
        is told already (RMK-2507)."""
        if channel_id in self._sources:
            await self._detach_source(channel_id)

    async def _stop_source(
        self, channel_id: str, source: SourceProvider, task: asyncio.Task[None] | None
    ) -> None:
        """Stop *source*, then its runner *task*. A cut (the kit's close
        once its grace ran out, RFC §12.10.4) stops waiting for ``stop()``
        and cuts it, and the runner task ends all the same: it is the kit's
        own, and honours its cancellation."""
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

    async def _run_source(
        self,
        channel_id: str,
        source: SourceProvider,
        emit: Callable[[InboundMessage], Awaitable[InboundResult]],
        announcer: _ConnectionAnnouncer,
        auto_restart: bool,
        restarts: _Restarts,
        logger: logging.Logger,
        unwinding: asyncio.Task[None] | None = None,
    ) -> None:
        """Run *source*, started again after each failure with
        *auto_restart*, until *restarts* are spent: a ``start()`` that
        returns ends the source. A failure is announced after the end of
        the connection it cut, if one was announced (RFC §8.2). The run of
        the source a detach left *unwinding* ends first."""
        await self._after_its_last_run(source, announcer, unwinding)
        while True:
            connections = announcer.connections
            reports = _status_reports(source)
            try:
                logger.info("Starting source %s for channel %s", source.name, channel_id)
                await source.start(emit)
            except asyncio.CancelledError:
                logger.debug("Source %s cancelled", source.name)
                raise
            except Exception as e:
                if self._run_is_over(channel_id):
                    # A closing kit refuses what the source sends, and
                    # restarts nothing (RFC §12.10.4); a detach took the
                    # source back, its stop the likely cause (RMK-2507).
                    logger.debug("Source %s ended as it left the kit: %s", source.name, e)
                    return
                _list_failed_run(source, e, reports)
                await announcer.run_ended()
                connected = announcer.connections > connections
                attempt = restarts.failed(connected=connected)
                logger.exception("Source %s failed (attempt %d): %s", source.name, attempt, e)
                await self._emit_framework_event(
                    "source_error",
                    channel_id=channel_id,
                    data={"source_name": source.name, "error": str(e), "attempt": attempt},
                )
                if not auto_restart:
                    raise
                if restarts.spent:
                    await self._give_source_up(channel_id, source, e, attempt, logger)
                    return
                delay = restarts.wait()
                logger.info(
                    "Restarting source %s in %.1f seconds (attempt %d%s)",
                    source.name,
                    delay,
                    attempt,
                    f"/{restarts.max_attempts}" if restarts.max_attempts else "",
                )
                await asyncio.sleep(delay)
                if self._run_is_over(channel_id):
                    return
            else:
                logger.info("Source %s stopped cleanly", source.name)
                self._let_ended_source_go(channel_id, source)
                return

    async def _after_its_last_run(
        self,
        source: SourceProvider,
        announcer: _ConnectionAnnouncer,
        unwinding: asyncio.Task[None] | None,
    ) -> None:
        """Wait for the run of *source* a detach left *unwinding*, then
        listen to the source with *announcer*: the old run's last statuses
        are no news of this attachment (RMK-2514)."""
        if unwinding is None:
            return
        await asyncio.wait({unwinding})
        if isinstance(source, BaseSourceProvider):
            source._watch_status(announcer)

    def _run_is_over(self, channel_id: str) -> bool:
        """Whether the current run, the runner task of *channel_id*'s
        source, runs no more: the kit closes, or a detach, from its run's
        own code too, took it back, the same source attached there again
        since included (RMK-2514)."""
        return self._closed or self._source_tasks.get(channel_id) is not asyncio.current_task()

    async def _give_source_up(
        self,
        channel_id: str,
        source: SourceProvider,
        error: Exception,
        attempts: int,
        logger: logging.Logger,
    ) -> None:
        """*source* failed its last restart: the kit starts it no more."""
        logger.error("Source %s exhausted after %d attempts, giving up", source.name, attempts)
        await self._emit_framework_event(
            "source_exhausted",
            channel_id=channel_id,
            data={"source_name": source.name, "attempts": attempts, "last_error": str(error)},
        )

    def _let_ended_source_go(self, channel_id: str, source: SourceProvider) -> None:
        """*source*'s start() returned on its own: the kit lets it go, and
        tells its end as a detach does (RFC §8.2, RMK-2395). A start() that
        a detach or the close ended is theirs to tell: they took the source
        back first, the same source attached again since included."""
        if self._source_tasks.get(channel_id) is not asyncio.current_task():
            return
        del self._sources[channel_id]
        self._source_tasks.pop(channel_id, None)
        self._tell_end(channel_id, source, self._stop_announcing(channel_id, source))

    def _tell_end(
        self,
        channel_id: str,
        source: SourceProvider,
        announcer: _ConnectionAnnouncer,
        *,
        cut: bool = False,
    ) -> None:
        """Tell the end of *source*, out of the kit's sources, from a task
        of its own (:meth:`_announce_end`): the kit's running work, which
        the close waits for or cuts (RFC §12.10.4). The end of a detach
        that was *cut* is told whole all the same (:meth:`_announce_end`)."""
        task = start_named(
            self._announce_end(channel_id, source, announcer, whole=cut),
            name=f"roomkit-source-ended-{channel_id}",
        )
        announcer.ending(task)
        task.add_done_callback(self._pending_hook_tasks.discard)
        task.add_done_callback(lambda _: self._forget_announcer(channel_id, announcer))
        self._pending_hook_tasks.add(task)

    def _forget_announcer(self, channel_id: str, announcer: _ConnectionAnnouncer) -> None:
        """The end *announcer* tells was told: *channel_id* keeps it no
        more, unless a source attached since has its own there."""
        if self._source_announcers.get(channel_id) is announcer:
            del self._source_announcers[channel_id]

    async def _announce_end(
        self,
        channel_id: str,
        source: SourceProvider,
        announcer: _ConnectionAnnouncer,
        *,
        whole: bool = False,
    ) -> None:
        """Emit ``source_disconnected`` after the news of *source*'s
        statuses, if a connection is announced, then ``source_detached``
        (RFC §8.2): the source is out of the kit's sources.

        The kit's close cuts this task as its running work, with the news
        before it. Told *whole*, the end of a detach the close cut (a
        ``stop()`` that never returned) is told all the same: the
        connection, if still announced, then the detach. That end starts
        as the close cuts what is left, which cuts it in turn; cut once, it
        is not cut again, and the close's unwind waits for it (RFC
        §12.10.4, RMK-2548)."""
        try:
            await announcer.run_ended(left=True)
        except asyncio.CancelledError:
            if not (whole and self._closed):
                raise
            await announcer.end_cut()
            await self._emit_source_detached(channel_id, source)
            raise
        await self._emit_source_detached(channel_id, source)

    async def _emit_source_detached(self, channel_id: str, source: SourceProvider) -> None:
        """Emit ``source_detached`` for *source*, out of *channel_id*."""
        await self._emit_framework_event(
            "source_detached",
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


def _status_reports(source: SourceProvider) -> int:
    """How many statuses *source* has told so far; 0 for a source on the
    bare interface, which tells the kit none."""
    return source._status_reports if isinstance(source, BaseSourceProvider) else 0


def _list_failed_run(source: SourceProvider, error: Exception, reports: int) -> None:
    """*source*'s ``start()`` raised *error*: unless the run told its own
    ERROR (it told statuses since *reports*, and its status, the one
    listed, is ERROR), the kit sets the source in ERROR with the failure's
    text, so that its listed status follows the end of its connection and
    its ``source_error``, through the restart wait and once it is given
    up; its next run tells its own (RFC §6.5, RMK-2474). A source on the
    bare interface keeps the status it tells."""
    if not isinstance(source, BaseSourceProvider):
        return
    if source.status is SourceStatus.ERROR and source._status_reports > reports:
        return
    source._set_status(SourceStatus.ERROR, str(error))


class _Restarts:
    """The restarts of one attached source: its consecutive failures
    counted, and the wait before each restart, which doubles from the
    first up to the cap. Both start over after a failure that follows a
    connection (RMK-2195): a source given up keeps failing, rather than
    failed now and then over a long life."""

    def __init__(self, first: float, cap: float, max_attempts: int | None) -> None:
        self.max_attempts = max_attempts
        self.attempt = 0
        self._first = self._next = first
        self._cap = cap

    def failed(self, *, connected: bool) -> int:
        """Count a failure of ``start()``, *connected* if the source told
        it connected since it was started; the failure's number."""
        if connected:
            self.attempt, self._next = 0, self._first
        self.attempt += 1
        return self.attempt

    @property
    def spent(self) -> bool:
        return self.max_attempts is not None and self.attempt >= self.max_attempts

    def wait(self) -> float:
        """The wait before the next restart; the one after it doubles."""
        wait, self._next = self._next, min(self._next * 2, self._cap)
        return wait


class _ConnectionAnnouncer:
    """Announces the connections of one source a kit attached (RFC §8.2):
    the listener of its statuses, which emits ``source_connected`` each time
    the source tells it connected, and ``source_disconnected`` once that
    connection is over (RMK-2195), on the kit's loop, in the order the
    source told them, once the attachment's ``source_attached`` has
    reached every handler. Every ``source_connected`` is followed by one
    ``source_disconnected``, told here, at the end of a run of the source
    or as it leaves the kit, on its own or detached (:meth:`run_ended`). A
    source on the bare interface tells no status: its runs' and its own
    ends wait for its attachment all the same."""

    def __init__(
        self,
        kit: SourceOpsMixin,
        channel_id: str,
        source: SourceProvider,
        on_remove: Callable[[], None] | None,
    ) -> None:
        self._on_remove = on_remove
        self.kit = kit
        self._loop = asyncio.get_running_loop()
        self._attached: asyncio.Future[None] = self._loop.create_future()
        """Done once ``source_attached`` was emitted: the news waits for it."""
        self._attacher: asyncio.Task[object] | None = asyncio.current_task()
        """The task that emits ``source_attached``, whose handlers run in
        it, until it did: a ``close()`` called from under it lets the news
        go on (:meth:`_after_attachment`)."""
        self.dropped = False
        """Set by a detach, the close's included (:meth:`drop`): news not
        told yet is none then, but the source's end."""
        self.removed = False
        """Set once the source is out of the kit's sources, detached or let
        go: its end follows, which a source attached to its channel since
        follows in turn (:meth:`after_end`)."""
        self.connected = False
        """Whether a ``source_connected`` was emitted with no
        ``source_disconnected`` after it."""
        self.connections = 0
        """How many times the source told it connected: the kit's restarts
        start over after one."""
        self._left = False
        self._last: asyncio.Task[None] | None = None
        self._telling: set[asyncio.Task[None]] = set()
        """The news and the end still being told: their handlers' code is
        what the end waits for."""
        self._ended: asyncio.Future[None] = self._loop.create_future()
        """Done once the source's end was told, or cut."""
        self._channel_id = channel_id
        self._source = source

    def __call__(self, status: SourceStatus) -> None:
        """The source told *status*. It may tell it from a thread of its
        own: the news goes back to the kit's loop, news if it reaches the
        loop before the source's end is told."""
        try:
            on_loop = asyncio.get_running_loop() is self._loop
        except RuntimeError:
            on_loop = False
        if on_loop:
            self._schedule(status)
            return
        with contextlib.suppress(RuntimeError):  # the kit's loop has closed
            self._loop.call_soon_threadsafe(self._schedule, status)

    def told_from(self, task: asyncio.Task[None]) -> None:
        """``source_attached`` is emitted from *task*, which waits for the
        end of the source attached before, not from the attacher's."""
        self._attacher = task

    def ending(self, end: asyncio.Task[None]) -> None:
        """*end* tells the source's end (``source_detached``)."""
        self._telling.add(end)
        end.add_done_callback(self._end_told)

    def _end_told(self, end: asyncio.Task[None]) -> None:
        self._telling.discard(end)
        if not self._ended.done():
            self._ended.set_result(None)

    def retire(self) -> None:
        self.removed = True
        if self._on_remove is not None:
            # Wake one emitter. Each refused waiter releases the permit for the next.
            self._on_remove()
            self._on_remove = None

    def end_to_follow(self) -> bool:
        """Whether a source attached to the channel now is announced after
        this one's end (RFC §8.2): the source left the kit and its end is
        not told yet, and the current code does not run under its news or
        its end (a handler of them), which that end waits for, as a
        ``close()`` called from there does not wait for it."""
        return (
            self.removed and not self._ended.done() and self._telling.isdisjoint(spared_by_close())
        )

    async def after_end(self) -> None:
        """Wait until the source's end was told, unless a ``close()`` of
        the kit is called from under its news or its end (RFC
        §12.10.4)."""
        callers = self.kit._shutdown_callers
        while not self._ended.done() and self._telling.isdisjoint(
            {*callers.acting, *callers.under}
        ):
            await asyncio.wait(
                {self._ended, callers.joined()}, return_when=asyncio.FIRST_COMPLETED
            )

    def attachment_told(self) -> None:
        """``source_attached`` reached every handler, or its emission was
        cut: the news and the end waiting for it go on."""
        self._attacher = None
        if not self._attached.done():
            self._attached.set_result(None)

    def drop(self) -> None:
        """A detach took the source back: news not told yet is none. Its
        end follows (:meth:`run_ended`), after the attachment, which a
        detacher in one of its handlers does not wait for."""
        self.dropped = True

    def _schedule(
        self, status: SourceStatus | None, *, end: bool = False
    ) -> asyncio.Task[None] | None:
        """Tell *status*, ``None`` for the end of a run, after the news
        before it, as the kit's running work, which its close waits for or
        cuts (RFC §12.10.4); the news, none once the source's end is told,
        or once it was dropped, but its *end*."""
        if self._left or (self.dropped and not end):
            return None
        connected = status is SourceStatus.CONNECTED
        if connected:
            self.connections += 1
        task = start_named(
            self._tell(connected, self._last, end=end),
            name=f"roomkit-source-news-{self._channel_id}",
        )
        self._last = task
        self._telling.add(task)
        task.add_done_callback(self._telling.discard)
        task.add_done_callback(self.kit._pending_hook_tasks.discard)
        self.kit._pending_hook_tasks.add(task)
        return task

    async def _tell(
        self, connected: bool, previous: asyncio.Task[None] | None, *, end: bool
    ) -> None:
        """Announce the source *connected*, or its connection over, once
        the *previous* news was told, if the announced state changes: news
        a detach dropped is none, but the source's *end*."""
        if previous is not None:
            await self._after(previous)
        await self._after_attachment()
        if (
            (self.dropped and not end)
            or connected == self.connected
            or (connected and self.kit._closed)
        ):
            # Dropped by a detach, the connection is unchanged, or a closing
            # kit announces no new one.
            return
        self.connected = connected
        await self.kit._emit_framework_event(
            "source_connected" if connected else "source_disconnected",
            channel_id=self._channel_id,
            data={"source_name": self._source.name},
        )

    async def _after_attachment(self) -> None:
        """Wait until ``source_attached`` reached every handler, unless a
        ``close()`` of the kit is called from under it (a handler of it, on
        the attacher's task): the news is then told during it, as
        :meth:`_after` tells it (RFC §12.10.4)."""
        callers = self.kit._shutdown_callers
        while not self._attached.done() and self._attacher not in {
            *callers.acting,
            *callers.under,
        }:
            await asyncio.wait(
                {self._attached, callers.joined()}, return_when=asyncio.FIRST_COMPLETED
            )

    async def _after(self, news: asyncio.Task[None]) -> None:
        """Wait until *news* was told, unless a ``close()`` of the kit is
        called from under it (a handler of it): that news ends after the
        close, which waits for the news after it (RFC §12.10.4)."""
        callers = self.kit._shutdown_callers
        while not news.done() and news not in {*callers.acting, *callers.under}:
            await asyncio.wait({news, callers.joined()}, return_when=asyncio.FIRST_COMPLETED)

    async def end_cut(self) -> None:
        """The kit's close cut the source's end as it was told: once the
        news before it and the attachment ended, cut too, the connection,
        if still announced, is told over (RFC §8.2, RMK-2548)."""
        if self._last is not None:
            await asyncio.wait({self._last})
        await self._after_attachment()
        if not self.connected:
            return
        self.connected = False
        await self.kit._emit_framework_event(
            "source_disconnected",
            channel_id=self._channel_id,
            data={"source_name": self._source.name},
        )

    async def run_ended(self, *, left: bool = False) -> None:
        """A run of the source ended: the connection announced, if any, is
        over, told after the news before it. *left*: the source left the
        kit, on its own or detached, and what it tells from then on, from a
        thread as it ended or after, is no news; its end is told, the news
        a detach dropped not.

        A run that failed tells its end once the loop has run what the
        source handed it from a thread before failing: a connection told
        that way is announced before its end and the run's
        ``source_error`` (RFC §8.2). The end of a source that left is told
        from a task of its own, which runs after such news already."""
        if not left:
            await asyncio.sleep(0)
        news = self._schedule(None, end=left)
        if left:
            self._left = True
        if news is not None:
            await asyncio.wait({news})
