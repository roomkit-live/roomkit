"""LaneExecutionMixin — the framework side of the delivery lanes.

The engine (:mod:`roomkit.core.lanes`) owns ordering; this mixin owns what a
plan *means*: committing an event together with its plan (the third commit
gate next to ``_persist_committed`` / ``_commit_indexed``), executing a
plan's delivery set, firing the per-event aftermath, and turning response
events into fresh commit passes (RFC §10.1 step 14 — reentry passes take the
room lock anew; they are never drained inside the trigger's lock tenure).
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
from contextlib import AbstractAsyncContextManager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from roomkit.core._changes import with_target
from roomkit.core._failure_log import needs_reporting
from roomkit.core._history_boundary import with_history_tail
from roomkit.core._native_changes import ids_to_record, read_change_deliveries
from roomkit.core._observed import Observed, observed_once_over
from roomkit.core._queued_injections import QueuedInjections
from roomkit.core._reentrance import ReentryBudget, section
from roomkit.core.event_router import (
    CHAIN_DEPTH_LIMIT,
    CHANNEL_NOT_REGISTERED,
    BroadcastResult,
    reply_turn_entry,
)
from roomkit.core.exceptions import KitClosedError, RoomNotFoundError, error_type_name
from roomkit.core.lanes import anchor_index
from roomkit.core.locks import held_lease, lending_hook
from roomkit.core.mixins.helpers import (
    _RECENT_EVENTS_LIMIT,
    HelpersMixin,
    _refuses_writes,
    _unless_created_again,
)
from roomkit.core.mixins.inbound_locked import (
    _Blocked,
    _Ready,
    _Refused,
    committed_in,
    mutation_plan,
    takes_instruction,
    target_update,
    with_counters,
    within_answer_scope,
)
from roomkit.core.task_utils import await_unless_cut, start_named
from roomkit.core.visibility import (
    answer_scope,
    answers_reach,
    intersect_visibility,
    narrowed_to_target,
    narrower_scope,
    with_committed_visibility,
    without_framework_mark,
)
from roomkit.models.delivery import DeliveryError, DeliveryResult, is_silent_report
from roomkit.models.enums import ChannelCategory, EventStatus, EventType, HookTrigger, Visibility
from roomkit.models.event import EventSource, RoomEvent
from roomkit.models.response_metadata import (
    ResponseMetadata,
    add_turn_entry,
    merge_caller_record,
    merge_channel_record,
)
from roomkit.telemetry.base import SpanKind, span_error
from roomkit.telemetry.context import get_current_span, restored_span
from roomkit.turns.owner import unread_dropped_on_failure

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from datetime import datetime

    from roomkit.channels.base import Channel
    from roomkit.core._closing import DoorRuns
    from roomkit.core.event_router import BroadcastResult, EventRouter
    from roomkit.core.hooks import HookEngine, SyncPipelineResult
    from roomkit.core.lanes import DeliveryCascade, DeliveryPlan, RoomLaneRegistry
    from roomkit.core.locks import RoomLockManager
    from roomkit.models.channel import ChannelBinding, ChannelOutput
    from roomkit.models.context import RoomContext
    from roomkit.store.base import ConversationStore
    from roomkit.telemetry.base import TelemetryProvider

logger = logging.getLogger("roomkit.framework")


def _delivery_results(result: BroadcastResult) -> dict[str, DeliveryResult]:
    """Per-channel outcomes of one delivery set (RFC §5.13, §10.1 step 18).

    ``errors_exc`` carries the live exception, so the report says what the
    retry loop would decide rather than re-deriving it from a message string.
    """
    results: dict[str, DeliveryResult] = {}
    for channel_id, output in result.delivery_outputs.items():
        provider_result = output.provider_result
        results[channel_id] = DeliveryResult(
            channel_id=channel_id,
            status="sent",
            provider_message_id=(
                provider_result.provider_message_id if provider_result is not None else None
            ),
            provider_result=provider_result,
        )
    for channel_id, message in result.errors.items():
        exc = result.errors_exc.get(channel_id)
        provider_result = getattr(exc, "provider_result", None)
        results[channel_id] = DeliveryResult(
            channel_id=channel_id,
            status="failed",
            provider_message_id=(
                provider_result.provider_message_id if provider_result is not None else None
            ),
            error=_delivery_error(message, exc),
            provider_result=provider_result,
        )
    return results


def _delivery_error(message: str, exc: BaseException | None) -> DeliveryError:
    """A failed target's error: its exception's code and retryability, or
    for an agent the event solicits that is not registered, which ran no
    turn, ``channel_not_registered``, not retryable (RFC §10.2 step 3).

    Only a boolean ``retryable`` says whether to retry, as the retry loop
    and the breaker read it (RFC §13.2): any other value says nothing, and
    the error reads retryable, as the loop retried it (RMK-2489)."""
    if exc is None and message == CHANNEL_NOT_REGISTERED:
        return DeliveryError(code=CHANNEL_NOT_REGISTERED, message=message, retryable=False)
    declared = getattr(exc, "retryable", None)
    return DeliveryError(
        code=str(getattr(exc, "code", None) or error_type_name(exc))
        if exc is not None
        else "DeliveryFailed",
        message=message,
        retryable=declared if isinstance(declared, bool) else True,
    )


def scoped(
    response: RoomEvent, scope: str | None, bindings: Iterable[ChannelBinding]
) -> RoomEvent:
    """*response* within *scope*, where the answers of the message its
    cascade derives from may go, if it names any (RFC §5.12, §7.3): the
    visibility its channel gave it intersected with *scope*, never wider, a
    listed channel's category read from the room's *bindings* as the plan
    read them.

    The scope rides the response as its ``response_visibility`` too,
    intersected with any the channel gave it, so whatever answers the
    response, buffered or streamed, at any depth, stays within the
    perimeter the message asked for.
    """
    scope = answer_scope(scope)
    if scope is None:
        return response
    categories = {binding.channel_id: binding.category for binding in bindings}
    visibility = intersect_visibility(response.visibility, scope, categories.get)
    carried = narrower_scope(response.response_visibility, scope, bindings)
    return response.model_copy(update={"visibility": visibility, "response_visibility": carried})


def _unavailable_targets(plan: DeliveryPlan, result: BroadcastResult) -> list[str]:
    """The targets the event addressed that no intelligence of the set
    reached (RFC §10.1 step 18); none for a silent report, which asks no
    agent (§10.1.2 rule 4)."""
    if is_silent_report(plan.event):
        return []
    intelligence = {
        target.channel_id
        for target in plan.targets
        if target.category == ChannelCategory.INTELLIGENCE
    }
    if plan.defers_solicitation:
        # A discussion asks its agents later, one turn at a time (RFC
        # §19.7.5): an addressed agent bound to the room is not unavailable.
        return [t for t in plan.event.addressed_to or [] if t not in intelligence]
    # An agent not registered was not reached: it failed before any turn.
    failed = {ch for ch, error in result.errors.items() if error != CHANNEL_NOT_REGISTERED}
    reached = result.outputs.keys() | failed
    return [
        target
        for target in plan.event.addressed_to or []
        if target not in intelligence or target not in reached
    ]


@dataclass(slots=True, frozen=True)
class DeliverySource:
    """Planning inputs a caller resolved for an event: its sender's binding
    and the context it is planned with.

    A stream's row reads the room's context under the lock at its commit and
    is planned with it (``LaneSink``), so the commit itself reads nothing
    more.
    """

    binding: ChannelBinding
    context: RoomContext


def _stamped(event: RoomEvent, source: DeliverySource | None) -> RoomEvent:
    """*event* with the visibility it is committed with: its own narrowed by
    its sender's binding (RFC §7.3), when the room binds the sender."""
    if source is None:
        return event
    return with_committed_visibility(event, source.binding, source.context.bindings)


def _delivery_source(context: RoomContext, channel_id: str) -> DeliverySource | None:
    """Who sends and against what state, read off *context*.

    ``None`` when the sender has no binding: there is nothing to broadcast
    from, and the event commits as a plain cursor entry.
    """
    binding = context.get_binding(channel_id)
    return DeliverySource(binding=binding, context=context) if binding is not None else None


def _log_refused(room_id: str, event: RoomEvent) -> None:
    """Log that *event* was refused by the room's status gate (RFC §5.1)."""
    logger.debug("Room %s refuses writes; %s not committed", room_id, event.type.value)


@runtime_checkable
class LaneExecutionHost(Protocol):
    """Contract: capabilities a host class must provide for LaneExecutionMixin.

    Attributes provided by the host's ``__init__``:
        _store: Conversation store.
        _channels: Channel registry.
        _hook_engine: Hook engine for AFTER_BROADCAST / mutation / ON_ERROR.
        _lock_manager: Room lock, taken fresh by each reentry pass.
        _lanes: The delivery-lane registry.
        _max_chain_depth: Chain depth ceiling (RFC §8.3).
        _telemetry: Telemetry / tracing provider.

    Methods provided by the host class (RoomKit):
        _get_router: Lazily create / return the ``EventRouter``.
    """

    _store: ConversationStore
    _channels: dict[str, Channel]
    _hook_engine: HookEngine
    _lock_manager: RoomLockManager
    _door_runs: DoorRuns
    _lanes: RoomLaneRegistry
    _max_chain_depth: int
    _telemetry: TelemetryProvider

    def _get_router(self) -> EventRouter: ...


class LaneExecutionMixin(HelpersMixin):
    """Commit-with-plan gate and lane-executor callbacks.

    Host contract: :class:`LaneExecutionHost`.
    """

    _lock_manager: RoomLockManager
    _max_chain_depth: int
    _discussions: dict[str, Any]  # rooms a discussion holds (RFC §19.7.5)
    _telemetry: TelemetryProvider

    # Cross-mixin methods — attribute annotations avoid MRO shadowing
    _get_router: Any  # RoomKit._get_router
    _handle_block: Any  # InboundLockedMixin
    _check_change: Any  # InboundLockedMixin
    _gate_commit: Any  # InboundLockedMixin
    _store_blocked: Any  # InboundLockedMixin
    _announce_blocked: Any  # InboundLockedMixin
    _process_streaming_responses: Any  # InboundStreamingMixin
    _lane_injected_events: Any  # InjectedEventsMixin
    _run_queued: Any  # InjectedEventsMixin

    # -- The planned commit gate --

    async def _commit_to_lane(
        self,
        room_id: str,
        event: RoomEvent,
        cascade: DeliveryCascade,
        plan_factory: Callable[[RoomEvent], DeliveryPlan | None] | None,
        *,
        policy_aware: bool = True,
        target: RoomEvent | None = None,
        snapshot: RoomContext | None = None,
    ) -> RoomEvent | None:
        """Commit an event and enqueue its delivery plan in one gate.

        ``plan_factory`` receives the committed event (authoritative index)
        and returns its plan — or ``None`` when there is nothing to deliver,
        which reduces the commit to a cursor entry. An event the persistence
        policy excludes is delivered but not stored: its plan joins the lane
        index-less, anchored behind the room's ``latest_index``, and moves no
        cursor (RFC §14.3 — an unstored event consumes no index).

        *target* is what an edit or a delete writes on its target, committed
        in the event's own transaction (RFC §10.3, §14.3). *snapshot* is the
        room's context the lock read, which the author's record is made from
        (:meth:`_commit`).

        Runs under the room lock (planning reads binding state consistent
        with the committed timeline, RFC §10.1 step 12).
        """
        # An instruction takes the same index-less path whatever the policy:
        # it is delivered to the agent it directs and never stored (RFC
        # §10.1.1).
        discussion = self._discussions.get(room_id)
        if discussion is not None and takes_instruction(discussion, event):
            # The discussion gives the agent its turn (RFC §19.7.5 rule 7).
            await discussion.queue_instruction(event)
            return None
        if event.type == EventType.INSTRUCTION or (
            policy_aware
            and self._persistence_policy is not None
            and not self._persistence_policy.should_persist(event.type)
        ):
            await self._write_unstored_change(room_id, target)
            if plan_factory is not None:
                if event.type != EventType.INSTRUCTION:
                    # Delivered unstored, still a turn its readers name.
                    event = await self._with_author(room_id, event, snapshot)
                plan = plan_factory(event)
                if plan is not None:
                    anchor = await self._anchor_of(room_id, cascade, plan)
                    cascade.retain()
                    self._enqueue_committed(room_id, plan, cascade, index=None, after_index=anchor)
            return None
        committed = await self._commit(
            room_id, event, target=target, activity=True, snapshot=snapshot
        )
        plan = plan_factory(committed) if plan_factory is not None else None
        if plan is not None and plan.mutation_hook is not None:
            plan.mutation_context = with_counters(plan.context, committed)
        if plan is None:
            await self._note_committed_index(room_id, committed.index)
        else:
            cascade.retain()
            self._enqueue_committed(room_id, plan, cascade, index=committed.index)
        if discussion is not None:
            await self._queue_for_discussion(discussion, committed, plan)
        return committed

    async def _anchor_of(self, room_id: str, cascade: DeliveryCascade, plan: DeliveryPlan) -> int:
        """The anchor of *plan*'s index-less set placed under the room's
        lock: the room's latest index, read from the store (RFC §13.5). A
        read the store fails is the cascade's error, not the call's raise:
        the event is decided, and a later failure goes on the result (RFC
        §10.1.1 rule 5). The set then waits for no other process's index,
        behind the sets of this process placed before it in its room's
        lane."""
        try:
            room = await self._store.get_room(room_id)
        except Exception as exc:
            logger.warning(
                "The latest index of room %s could not be read; its delivery set "
                "waits for no other process's delivery",
                room_id,
                exc_info=True,
            )
            cascade.record_error(exc)
            return self._lanes.own_anchor(room_id, plan.context.room.created_at)
        return anchor_index(None if room is None else room.latest_index)

    async def _queue_for_discussion(
        self, discussion: Any, committed: RoomEvent, plan: DeliveryPlan | None
    ) -> None:
        """Queue whom a committed event asks for (RFC §19.7.5 rule 8), once its
        index has reached the lane: a failure of the discussion's own never
        leaves a committed event undelivered."""
        try:
            await discussion.on_committed(committed, plan)
        except Exception:
            logger.exception(
                "The discussion of room %s did not read event %s",
                committed.room_id,
                committed.id,
            )

    async def _commit_and_deliver(
        self,
        room_id: str,
        event: RoomEvent,
        source: str | DeliverySource,
        *,
        exclude_delivery: set[str] | None = None,
        policy_aware: bool = True,
        cascade: DeliveryCascade | None = None,
        hook_result: SyncPipelineResult | None = None,
        gate_status: bool = True,
        budget: ReentryBudget | None = None,
    ) -> RoomEvent | None:
        """Commit an event and hand its delivery to the room's lane.

        The one entry point for a caller that owns an event end to end (a
        greeting) rather than committing it and then broadcasting it where it
        stands. Inline
        execution satisfies per-room order only while nothing else can
        deliver for the room (RFC §10.2), and committing publishes the
        index on the delivery cursor, which is precisely what releases the
        lane to execute the *next* one. Going through the lane keeps the
        single ordering authority: the cursor advances after this event's
        delivery set has run, never before it.

        ``source`` is the sending channel's id, resolved from one read of the
        room's context under its lock. A caller that resolved its
        :class:`DeliverySource` itself passes that instead: the commit then
        reads nothing, and the store still assigns the index atomically
        (RFC §8.1).

        The event is an agent's output like any other (RFC §19.3.1): what
        the other agents answer to it re-enters, and a stream one of them
        starts is read (§8.3), never discarded.

        Pass ``cascade`` to enqueue without waiting — for a caller emitting
        a run of events that must not block on each one's delivery; that
        caller owns the single wait at the end, and the reading of the
        streams the run started.

        ``budget`` is what the cascade this call makes draws on, the budget of
        the room's work a caller stands in (RFC §8.3): one of its own unset.

        ``hook_result`` carries effects from an already allowed sync hook
        pipeline. Tasks and observations join the plan's post-delivery work;
        injected events are committed after their triggering event.

        The room's status gate (RFC §5.1) reads the room before the commit.
        A caller that gates its event itself passes ``gate_status=False``.
        With a resolved ``source`` the commit then takes no lock and reads
        nothing, but for the anchor of a row the persistence policy excludes.
        A ``str`` source is resolved per event, from one read of the room's
        context under its lock, which the status gate and the sender's
        binding read too (RFC §10.1 steps 6 and 12).

        Returns the committed event, or ``None`` when the persistence
        policy excluded it (delivered, unstored — RFC §14.3).
        """

        own_cascade = cascade is None
        if cascade is None:
            cascade = self._cascades.new(
                room_id,
                reentry_budget=budget if budget is not None else self._max_chain_depth * 10,
            )

        if isinstance(source, str):
            async with self._lock_manager.locked(room_id):
                context = await self._existing_room_context(room_id)
                if context is None or (gate_status and _refuses_writes(context.room)):
                    _log_refused(room_id, event)
                    return None
                resolved = _delivery_source(context, source)
                stamped = _stamped(await self._with_thread_root(room_id, event), resolved)
                self._door_runs.committing(stamped)
                committed = await self._commit_to_lane(
                    room_id,
                    stamped,
                    cascade,
                    self._plan_factory(resolved, exclude_delivery, hook_result),
                    policy_aware=policy_aware,
                )
        else:
            # The status gate holds at every point the timeline grows (RFC §5.1).
            if gate_status and await self._room_refuses_writes(room_id):
                _log_refused(room_id, event)
                return None
            resolved = source
            committed = await self._commit_resolved(
                room_id,
                event,
                resolved,
                cascade,
                self._plan_factory(resolved, exclude_delivery, hook_result),
                policy_aware=policy_aware,
            )

        if hook_result is not None:
            context = (
                resolved.context if resolved is not None else await self._build_context(room_id)
            )
            if resolved is None:
                # A detached source has no delivery plan to collect its effects.
                await self._persist_side_effects(
                    room_id,
                    hook_result.tasks,
                    hook_result.observations,
                    committed or event,
                    context,
                )
            if hook_result.injected_events:
                await self._lane_injected_events(
                    hook_result.injected_events, room_id, cascade, cause=committed or event
                )

        # Past its commit: the kit's close no longer cuts the call, but its
        # delivery (RFC §12.10.4).
        self._door_runs.committed()
        # Off the lock: waiting under it would deadlock the lane against its
        # own caller, and ``wait()`` short-circuits rather than hang.
        if own_cascade:
            await self._finish_cascade(cascade, room_id)
        return committed

    async def _commit_resolved(
        self,
        room_id: str,
        event: RoomEvent,
        resolved: DeliverySource,
        cascade: DeliveryCascade,
        plan_factory: Callable[[RoomEvent], DeliveryPlan | None] | None,
        *,
        policy_aware: bool,
    ) -> RoomEvent | None:
        """Commit *event*, its source resolved by its caller (a stream's row,
        under the room lock), with nothing read; but for an event in a
        thread, whose parent is rooted at its commit under the room lock a
        hard delete takes, so that a reply names a root the room holds as it
        commits (RFC §10.1 step 8)."""
        if event.parent_event_id is None:
            return await self._commit_to_lane(
                room_id,
                _stamped(event, resolved),
                cascade,
                plan_factory,
                policy_aware=policy_aware,
            )
        async with self._lock_manager.locked(room_id):
            rooted = await self._with_thread_root(room_id, event)
            return await self._commit_to_lane(
                room_id,
                _stamped(rooted, resolved),
                cascade,
                plan_factory,
                policy_aware=policy_aware,
            )

    async def _existing_room_context(self, room_id: str) -> RoomContext | None:
        """The room's context, or ``None`` when the room is gone. Call under
        the room lock, so the context is what the lock protects: the room's
        due timer transitions are applied first (RFC §5.1), as at any
        section that reads its status."""
        try:
            context = await self._build_context(room_id)
        except RoomNotFoundError:
            return None
        return await self._room_timers.due_context(context, lambda: self._build_context(room_id))

    def _plan_factory(
        self,
        source: DeliverySource | None,
        exclude_delivery: set[str] | None,
        hook_result: SyncPipelineResult | None = None,
    ) -> Callable[[RoomEvent], DeliveryPlan] | None:
        """The plan builder ``_commit_to_lane`` calls on the committed event.

        ``None`` in, ``None`` out — the commit reduces to a cursor entry.
        The event's ``response_visibility`` scopes what re-enters from its
        delivery set, as the root plan's does (a streamed segment carries
        its trigger's).
        """
        if source is None:
            return None
        router = self._get_router()

        def factory(committed: RoomEvent) -> DeliveryPlan:
            plan = router.plan(
                committed,
                source.binding,
                with_history_tail(
                    source.context,
                    [*source.context.recent_events, committed],
                    _RECENT_EVENTS_LIMIT,
                ),
                exclude_delivery=exclude_delivery,
            )
            plan.response_visibility = committed.response_visibility
            if hook_result is not None:
                plan.hook_tasks = list(hook_result.tasks)
                plan.hook_observations = list(hook_result.observations)
            return plan

        return factory

    def _enqueue_exec(
        self,
        room_id: str,
        plan: DeliveryPlan,
        cascade: DeliveryCascade,
        *,
        index: int | None,
        after_index: int = -1,
    ) -> None:
        from roomkit.core.lanes import ExecEntry

        if plan.under_lock is not None:
            cascade.order_release(plan.under_lock)
        elif plan.emit_processed and (lease := held_lease(room_id, self._lock_manager)):
            cascade.preceding_releases = lease.released_answers

        # The room the set was placed in, as its plan's context read it under
        # the lock: a room created again under its id takes another lane.
        self._lanes.enqueue(
            room_id,
            ExecEntry(
                plan=plan,
                cascade=cascade,
                index=index,
                after_index=after_index,
                room_created_at=plan.context.room.created_at,
            ),
        )

    def _enqueue_committed(
        self,
        room_id: str,
        plan: DeliveryPlan,
        cascade: DeliveryCascade,
        *,
        index: int | None,
        after_index: int = -1,
    ) -> None:
        """Place a committed event's delivery set in the room's lane. Committed
        by a call a hook's body made under the room's lock, it waits there
        behind that body, until the hook is answered or given up (RFC §9.5.1
        Reentrance: "Made under the lock, its delivery waits in the lane
        behind the work that made it"), whatever the body awaits after the
        call returned; and so do the sets behind it."""
        plan.behind_hook = lending_hook(room_id, self._lock_manager)
        self._enqueue_exec(room_id, plan, cascade, index=index, after_index=after_index)

    def _consume_streams_when_cascade_completes(
        self, cascade: DeliveryCascade, room_id: str
    ) -> asyncio.Task[None]:
        """Arrange stream consumption for a detached caller.

        A ``send_event`` issued from inside a sync hook (under the room
        lock) or from a tool handler (inside the lane) cannot wait on its
        cascade — but a streaming provider's reply is only generated when
        its stream is consumed. This schedules the consumption on a clean
        background task (fresh context: an inherited ``_held_rooms`` would
        fake lock reentrancy), tracked like every fire-and-forget hook task.

        Returns the consumer task: its completion is when the caller's whole
        turn is over — cascade AND streamed responses — which is what a
        deferred ``process_inbound``'s :class:`DeliveryHandle` waits on. A
        consumption failure is recorded on the cascade so that handle can
        surface it; the fire-and-forget callers never look, as before.

        Trace continuity is explicit, never inherited (the same rule as
        ``DeliveryPlan.parent_span_id``): the caller's span is captured here
        and restored inside the task, so the streamed segments keep the
        parent the waiting path gives them. A ``framework.detached`` span,
        child of the caller's span and opened at the detachment instant,
        measures the tail — what a deferred call's caller did not wait for.
        It is not made current: it measures without re-parenting, so a
        streamed reply and a non-streaming one sit at the same depth.
        """
        telemetry = self._telemetry
        parent_id = get_current_span()
        parent_ctx = telemetry.get_span_context(parent_id) if parent_id is not None else None
        tail_span = telemetry.start_span(
            SpanKind.INBOUND_PIPELINE,
            "framework.detached",
            parent_id=parent_id,
            room_id=room_id,
        )

        async def _consume() -> None:
            with restored_span(parent_id, telemetry_ctx=parent_ctx, telemetry=telemetry):
                await cascade.wait_detached()
                if not cascade.streams or cascade.cancelled is not None:
                    return
                # An escape here would otherwise die un-retrieved on this
                # task while the waiting path propagates the same failure
                # to its caller — record it so a DeliveryHandle surfaces it.
                try:
                    stream_error, record = await self._process_streaming_responses(
                        cascade, room_id, response_events=cascade.response_events
                    )
                except Exception as exc:
                    logger.exception("Detached stream consumption failed for room %s", room_id)
                    cascade.record_error(exc)
                else:
                    merge_caller_record(cascade.response_metadata, record)
                    if stream_error is not None:
                        cascade.record_error(stream_error)

        def _end_tail(done: asyncio.Task[None]) -> None:
            # On the task's completion rather than inside it: close() cancels
            # the consumer before the telemetry provider closes, and a task
            # cancelled before its first step never runs a single line of
            # its coroutine — a span ended from within would stay open.
            if done.cancelled():
                status, message = "error", "cancelled"
            elif (exc := done.exception()) is not None:
                # Nothing in _consume escapes today; if something ever does,
                # retrieving it here silences asyncio's own warning, so the
                # failure must stay loud and reach the handle's waiter.
                logger.error("Detached tail failed for room %s", room_id, exc_info=exc)
                if isinstance(exc, Exception):
                    cascade.record_error(exc)
                status, message = "error", span_error(telemetry, exc)
            elif cascade.error is not None:
                status, message = "error", span_error(telemetry, cascade.error)
            elif cascade.cancelled is not None:
                status, message = "error", cascade.cancelled
            else:
                status, message = "ok", None
            telemetry.end_span(
                tail_span,
                status=status,
                error_message=message,
                attributes={"streams": len(cascade.streams)},
            )

        task = start_named(
            _consume(),
            name=f"roomkit-detached-streams-{room_id}",
            context=contextvars.Context(),
        )
        cascade.detach_reader(task)
        task.add_done_callback(_end_tail)
        self._hold_reader(task)
        return task

    def _hold_reader(self, task: asyncio.Task[Any]) -> None:
        """Hold a reader of a caller's streams, so the kit's close cuts it
        before it seals the lanes, with its other pending work."""
        task.add_done_callback(self._pending_hook_tasks.discard)
        self._pending_hook_tasks.add(task)

    async def _read_streams(
        self, cascade: DeliveryCascade, room_id: str
    ) -> tuple[Exception | None, ResponseMetadata]:
        """Read the streams a caller's delivery set started, as work the
        kit's close cuts with the deferred readers. A cut from elsewhere
        leaves the cut turn on the cascade, which the caller reports; the
        caller's own cancellation is raised (RFC §10.1). A failure met once
        the kit's close cut the turns is the cut's, not the caller's (RFC
        §12.10.4)."""
        _, read = await await_unless_cut(
            cascade.run(
                self._process_streaming_responses(
                    cascade, room_id, response_events=cascade.response_events
                ),
                name=f"roomkit-stream-reader-{room_id}",
                on_task=self._hold_reader,
                turn_work=True,
            )
        )
        if read is None:
            return None, ResponseMetadata()
        stream_error, record = read
        if cascade.cancelled == KitClosedError.code:
            return None, record
        return stream_error, record

    async def _finish_cascade(
        self,
        cascade: DeliveryCascade,
        room_id: str,
        *,
        caller_logs: bool = False,
        streamed_too: bool = False,
        detached: bool = False,
    ) -> tuple[Exception | None, ResponseMetadata]:
        """Wait for a caller's delivery set, then read every stream it started.

        A caller that cannot wait, from inside the room's lane or under its
        lock (a reentrant call from a hook or a tool handler), hands the
        reading to a background task instead: a streaming reply is only
        generated when its stream is read. So does a *detached* one, a call
        the room's work adopted, which answers at its commit (RFC §9.5.1):
        its delivery waits in the lane behind the work that made it. The
        rows the streams write join ``cascade.response_events``, beside the
        answers that re-enter while they are read. The reading runs as the
        cascade's owned work, so a cancelled caller does not leave it
        half-done.

        ``caller_logs`` says the caller receives a stream's failure (on
        ``InboundResult.error``, or raised) and logs it: the framework's own
        line for a stream with no streaming target then drops to DEBUG. A
        caller that does not wait never receives it, so a background read logs
        at the failure's own level. A stream a streaming target rendered keeps
        its line (RMK-403) unless ``streamed_too``: a caller that logs every
        failure of its turn itself, a delegation whose task logs it.
        """
        if detached:
            self._consume_streams_when_cascade_completes(cascade, room_id)
            return None, ResponseMetadata()
        completed = await cascade.wait()
        if cascade.cancelled is not None:
            await cascade.wait_drained()
        if not completed or cascade.waits_on_caller():
            self._consume_streams_when_cascade_completes(cascade, room_id)
        elif cascade.streams and cascade.cancelled is None:
            cascade.caller_logs = caller_logs
            cascade.caller_logs_streamed = caller_logs and streamed_too
            return await self._read_streams(cascade, room_id)
        return None, ResponseMetadata()

    # -- Lane executor callbacks (LaneHost) --

    async def _execute_plan(self, plan: DeliveryPlan, cascade: DeliveryCascade) -> BroadcastResult:
        """Execute one plan's delivery set (called by the lane executor), its
        intelligence targets' turns as *cascade*'s turn work (RFC §10.1)."""
        if plan.under_lock is not None:
            # Placed by work under the room's lock (a release from a hook):
            # its turn comes once that work is over, the lane holding its
            # place ahead of what the work commits after it (RFC §11.7.6).
            await plan.under_lock.until_over()
        if plan.rerun and await self._refuse_closed_rerun(plan):
            return BroadcastResult()
        await read_change_deliveries(self._store, plan)
        result = await self._get_router().execute_plan(plan, cascade=cascade)
        if not plan.rerun and self._store.records_delivery_results_alone:
            # Before the lane moves on, so that a change delivered next in
            # the room, in any process, reads them (RFC §5.13, §6.6). Under
            # the claim, never with the room lock (§13.5): the store's record
            # writes the map alone (§14.1).
            ids = ids_to_record(plan.event, _delivery_results(result), plan.targets)
            if ids:
                await self._write_delivery_record(plan.event, ids, under_room_lock=False)
        return result

    async def _record_ids_under_room_lock(
        self, plan: DeliveryPlan, result: BroadcastResult
    ) -> None:
        """Write the ids *plan*'s set keeps (RFC §5.13) on a store whose
        record does not write the map alone, once the set has left its place
        in the lane: under the room lock, as a failed set's record, since
        such a record reads the event and writes it back whole."""
        if plan.rerun or self._store.records_delivery_results_alone:
            return
        ids = ids_to_record(plan.event, _delivery_results(result), plan.targets)
        if ids:
            await self._write_delivery_record(plan.event, ids, under_room_lock=True)

    async def _refuse_closed_rerun(self, plan: DeliveryPlan) -> bool:
        """Whether the room closed while a regeneration waited in its lane:
        it is then refused as at its start, before the agent runs (RFC
        §13.6, §5.1), the refusal kept on the plan for its caller. A room
        created again under its id meanwhile is another room: the
        regeneration's own is gone (§13.5)."""
        room_id = plan.event.room_id
        room = _unless_created_again(
            await self._store.get_room(room_id), plan.context.room.created_at
        )
        if not _refuses_writes(room):
            return False
        plan.refusal = await self._refuse_closed_room(
            room_id,
            status=room.status if room is not None else None,
            operation="regenerate",
            event=plan.event,
        )
        return True

    def _store_dropped_side_effects(self, plan: DeliveryPlan) -> asyncio.Task[None] | None:
        """Start the write of what the hooks of *plan*'s event gave, its
        delivery set dropped by the room's lane before it ran (the kit's
        close, an index another worker declared lost): stored as a set that
        ran stores them, their tasks' ON_TASK_CREATED fired (RFC §10.1 step
        15). Started on a fresh context, since a drop may run under the room
        lock, and held as the kit's pending work, which its close gives its
        grace. None when the hooks gave nothing to store."""
        if not plan.fire_after_broadcast or not (plan.hook_tasks or plan.hook_observations):
            return None
        task = start_named(
            self._write_dropped_side_effects(plan),
            name=f"roomkit-dropped-side-effects-{plan.event.room_id}",
            context=contextvars.Context(),
        )
        task.add_done_callback(self._pending_hook_tasks.discard)
        self._pending_hook_tasks.add(task)
        return task

    async def _write_dropped_side_effects(self, plan: DeliveryPlan) -> None:
        """:meth:`_store_dropped_side_effects`'s write, under the planner's
        span, as a set's aftermath runs."""
        with restored_span(
            plan.parent_span_id,
            telemetry_ctx=plan.parent_span_ctx,
            telemetry=plan.parent_span_telemetry,
        ):
            await self._persist_side_effects(
                plan.event.room_id,
                list(plan.hook_tasks),
                list(plan.hook_observations),
                plan.event,
                plan.context,
                room_created_at=plan.context.room.created_at,
            )

    async def _record_failed_deliveries(
        self, event: RoomEvent, results: dict[str, DeliveryResult]
    ) -> None:
        """Persist the outcomes onto the event, but only when one of them failed.

        A delivery set that all succeeded needs no record: its absence *is* the
        record, and paying an UPDATE per event to write "everything worked"
        costs the whole message volume to answer a question nobody asks. A set
        with a failure in it is the one an operator comes back to hours later —
        "which channels did this never reach?" — and the live
        ``delivery_failed`` framework event has long since gone.

        The whole map is written, successes included, so the answer is complete
        rather than a list of casualties with no denominator. It is written on
        the event as stored, the results alone, under the room lock: the event
        as it stood at its commit would undo an edit or a delete committed
        during its delivery (RFC §10.3, §14.3).
        """
        if not any(r.status == "failed" for r in results.values()):
            return
        recorded = {channel_id: r.model_dump(mode="json") for channel_id, r in results.items()}
        await self._write_delivery_record(event, recorded, under_room_lock=True)

    async def _write_delivery_record(
        self, event: RoomEvent, recorded: dict[str, Any], *, under_room_lock: bool
    ) -> None:
        """Write *recorded* as *event*'s delivery outcomes, under the room
        lock when *under_room_lock*; a write that fails is logged and
        changes nothing the call reports (RFC §5.13)."""
        lock: AbstractAsyncContextManager[Any] = (
            self._lock_manager.locked(event.room_id) if under_room_lock else nullcontext()
        )
        try:
            async with lock:
                await self._store.record_delivery_results(event.room_id, event.id, recorded)
        except Exception:
            logger.warning(
                "Could not record delivery results for event %s",
                event.id,
                exc_info=True,
                extra={"room_id": event.room_id, "event_id": event.id},
            )

    async def _post_plan_effects(
        self, plan: DeliveryPlan, result: BroadcastResult, cascade: DeliveryCascade
    ) -> None:
        """Per-event aftermath, off the claim and off the room lock.

        Starts the RFC §10.3 mutation trigger first (observers see the
        mutation before the edit/delete event's own AFTER_BROADCAST), then —
        on the root pass — delivery reporting and the intelligence ON_ERROR
        funnel, then blocked-event commits, side effects and AFTER_BROADCAST
        (RFC §10.1 step 16: after the event's delivery set completes). The
        hooks run on tasks of their own: neither the call nor the room's
        next delivery waits for them (§9.3). A rerun (a regeneration)
        reports only its replies and keeps its side effects; it repeats
        nothing else of its first pass.
        """
        event = plan.event
        context = plan.context
        room_id = event.room_id
        # Before a failed set's record, which writes the whole map over it.
        await self._record_ids_under_room_lock(plan, result)

        if plan.mutation_hook is not None:
            trigger, target = plan.mutation_hook
            self._run_after_delivery(
                room_id, cascade, trigger, target, plan.mutation_context or context
            )

        if plan.injected:
            # Its targets' side effects are collected, as at any delivery
            # (RFC §9.4, §10.2 step 3), and its AFTER_BROADCAST fires like
            # any other's; no reentry and no delivery report follow it.
            await self._persist_side_effects(
                room_id,
                result.tasks,
                result.observations,
                event,
                context,
                result.metadata_updates,
                room_created_at=context.room.created_at,
            )
            if plan.fire_after_broadcast:
                await self._after_broadcast(cascade, event, context, processed=False)
            return

        # A failure before the cascade holds the streams leaves nobody to read them.
        with unread_dropped_on_failure(result.streaming_responses):
            if plan.emit_processed:
                # Root pass only: delivery tracking, partial-failure
                # reporting and the caller-facing error all describe the
                # trigger's own delivery set, never a reentry's.
                await self._report_root_pass(plan, result, cascade)
            elif plan.rerun:
                # A regeneration's delivery set was reported on its first pass;
                # its replies are the caller's (RFC §10.1 step 18).
                await self._settle_buffered_replies(cascade, event, context, result, root=True)

        # A stream any pass started is read by the caller (RFC §8.3); one a
        # reentry pass or a streamed segment's delivery started answers an
        # answer, and is chained.
        cascade.add_streams(
            result.streaming_responses,
            chained=not plan.answers_caller,
            room_created_at=plan.context.room.created_at,
        )

        await self._commit_blocked_events(
            room_id,
            result,
            plan.response_visibility,
            plan.context.bindings,
            max_chain_depth=plan.max_chain_depth,
            room_created_at=plan.context.room.created_at,
        )

        if plan.fire_after_broadcast:
            await self._persist_side_effects(
                room_id,
                plan.hook_tasks + result.tasks,
                plan.hook_observations + result.observations,
                event,
                context,
                result.metadata_updates,
                room_created_at=context.room.created_at,
            )
        if plan.fire_after_broadcast and not plan.rerun:
            await self._after_broadcast(cascade, event, context, processed=plan.emit_processed)
        elif plan.emit_processed:
            await self._emit_processed(event)

    async def _after_broadcast(
        self,
        cascade: DeliveryCascade,
        event: RoomEvent,
        context: RoomContext,
        *,
        processed: bool,
    ) -> None:
        """Start *event*'s AFTER_BROADCAST hooks (:meth:`_run_after_delivery`)
        and, when *processed*, emit ``event_processed`` once they have ended
        (RFC §8.2): at once when the event has none."""

        async def processed_event() -> None:
            await self._emit_processed(event)

        await self._hook_engine._fire_async_hooks(
            event.room_id,
            HookTrigger.AFTER_BROADCAST,
            event,
            context,
            budget=cascade.budget,
            then=processed_event if processed else None,
        )

    async def _emit_processed(self, event: RoomEvent) -> None:
        await self._emit_framework_event(
            "event_processed", room_id=event.room_id, event_id=event.id
        )

    def _run_after_delivery(
        self,
        room_id: str,
        cascade: DeliveryCascade,
        trigger: HookTrigger,
        payload: RoomEvent,
        context: RoomContext,
    ) -> None:
        """Start *trigger*'s ASYNC hooks once an event's delivery set has run
        (RFC §10.1 step 16, §10.3), and return at once (§9.3), each body as
        *cascade*'s delivery work: what it sends into the room while it runs
        draws on the cascade's hook calls, kept apart from its passes, so a
        hook that posts after every event stops at the cap (§9.5.1), and is
        one deeper than the hook's event (§8.3); a task it starts calls as
        work of its own."""
        self._hook_engine._start_async_hooks(
            room_id, trigger, payload, context, budget=cascade.budget
        )

    def _report_cut(
        self, plan: DeliveryPlan, result: BroadcastResult, cascade: DeliveryCascade
    ) -> None:
        """What a plan the kit's close cut delivered, to its caller (RFC
        §12.10.4): each target's result on the root pass, a send cut
        mid-way failed ``kit_closed``; nothing else of its aftermath runs."""
        if plan.emit_processed:
            cascade.delivery_results = _delivery_results(result)
            cascade.unavailable_targets = _unavailable_targets(plan, result)

    async def _report_root_pass(
        self, plan: DeliveryPlan, result: BroadcastResult, cascade: DeliveryCascade
    ) -> None:
        """Report the trigger's own delivery set to its caller: the delivery
        framework events, the failed deliveries, the addressed targets that
        no intelligence reached, and the buffered replies (RFC §10.1 step 18)."""
        event = plan.event
        await self._emit_delivery_events(event, result)
        cascade.delivery_results = _delivery_results(result)
        cascade.unavailable_targets = _unavailable_targets(plan, result)
        await self._record_failed_deliveries(event, cascade.delivery_results)
        await self._settle_buffered_replies(
            cascade, event, plan.context, result, root=plan.emit_processed
        )

    async def _emit_delivery_events(self, event: RoomEvent, result: BroadcastResult) -> None:
        """The framework events of *event*'s delivery set: each delivery that
        succeeded or failed, and a partial failure (RFC §8.2)."""
        room_id = event.room_id
        if result.errors:
            total = len(result.delivery_outputs) + len(result.errors)
            _log_partial_failure(result, total, room_id, event.id)
            await self._emit_framework_event(
                "broadcast_partial_failure",
                room_id=room_id,
                event_id=event.id,
                data={
                    "failed": len(result.errors),
                    "total": total,
                    "errors": result.errors,
                },
            )
        for ch_id in result.delivery_outputs:
            await self._emit_framework_event(
                "delivery_succeeded", room_id=room_id, event_id=event.id, channel_id=ch_id
            )
        for ch_id, error_msg in result.errors.items():
            await self._emit_framework_event(
                "delivery_failed",
                room_id=room_id,
                event_id=event.id,
                channel_id=ch_id,
                data={"error": error_msg},
            )

    async def _settle_buffered_replies(
        self,
        cascade: DeliveryCascade,
        event: RoomEvent,
        context: RoomContext,
        result: BroadcastResult,
        *,
        root: bool,
    ) -> None:
        """What a delivery set's buffered replies leave their caller (RFC
        §10.1 step 18), on the root pass and a regeneration's: each failure
        to ON_ERROR, the first as the cascade's
        error, before any stream's; each reply's end under ``turns``.

        A non-streaming channel has finished generation before the delivery
        set returns, so its record is final now. Streaming records stay live
        until their generators are consumed and are merged there instead:
        copying them here would freeze late tool writes.
        """
        await self._report_intelligence_errors(event, context, result)
        first_error = self._first_intelligence_error(result, context)
        if first_error is not None:
            cascade.record_error(first_error)
        for channel_id, output in result.outputs.items():
            if output.response_stream is None:
                record_buffered_reply(cascade, channel_id, output, root=root)

    async def _report_intelligence_errors(
        self, event: RoomEvent, context: RoomContext, result: BroadcastResult
    ) -> None:
        """Surface intelligence-channel failures to ON_ERROR so hosts can
        render an error card (transport delivery failures are not turn-level
        agent errors), each once: a turn that ended before its answer is an
        expected end, and a failure its own turn reported is not reported
        again (:func:`needs_reporting`). Fired off the room lock."""
        for binding in context.bindings:
            if binding.category != ChannelCategory.INTELLIGENCE:
                continue
            error_msg = result.errors.get(binding.channel_id)
            exc = result.errors_exc.get(binding.channel_id)
            # An agent not registered ran no turn: delivery_failed reports
            # it, ON_ERROR does not (RFC §10.2 step 3).
            if not error_msg or error_msg == CHANNEL_NOT_REGISTERED or not needs_reporting(exc):
                continue
            await self._fire_error_hook(
                event.room_id,
                context,
                EventSource(
                    channel_id=binding.channel_id,
                    channel_type=binding.channel_type,
                ),
                error=error_msg,
                # As the streaming path names it: the exception's type.
                error_type=error_type_name(exc) if exc is not None else "unknown",
                error_category="generation",
                chain_depth=event.chain_depth + 1,
                visibility=answers_reach(event),
                parent_event_id=event.parent_event_id,
                responds_to=event.id,
            )

    async def _commit_blocked_events(
        self,
        room_id: str,
        result: BroadcastResult,
        response_visibility: str | None = None,
        bindings: Iterable[ChannelBinding] = (),
        *,
        max_chain_depth: int | None = None,
        room_created_at: datetime | None = None,
    ) -> None:
        """Commit the records a delivery set blocked (RFC §8.1, §8.3, §14.3).

        Blocked events are still indexed: an agent not asked past the depth
        limit and a muted source's response (§7.5 rule 2) both land here,
        whichever path broadcast the trigger, each within the answer scope
        its trigger asked for, as a response is. A room that refuses writes
        takes neither, each refusal announced (§5.1), nor does one created
        again under its id since the set's room, created at
        *room_created_at* (§13.5). ``max_chain_depth`` is the limit the
        delivery set answered to when not the kit's (a discussion's turn,
        §19.7.5 rule 11).
        """
        for blocked in result.blocked_events:
            await self._commit_blocked_response(
                room_id,
                scoped(blocked, response_visibility, bindings),
                max_chain_depth=max_chain_depth,
                room_created_at=room_created_at,
            )

    async def _refuses_record(
        self, room_id: str, record: RoomEvent, room_created_at: datetime | None = None
    ) -> bool:
        """Whether the room's status refuses *record*, stored in place of a
        turn or a response it refuses (RFC §5.1, §8.3): the refusal announced
        as any refused pass's, ``operation = reentry`` (§8.2). Call under the
        room lock, which ``close_room()`` takes, once the room's due timer
        transitions are applied (§5.1). A room created again under its id
        since the one created at *room_created_at* is gone (§13.5)."""
        room = _unless_created_again(await self._room_timers.room_due(room_id), room_created_at)
        if not _refuses_writes(room):
            return False
        await self._refuse_closed_room(
            room_id,
            status=room.status if room is not None else None,
            operation="reentry",
            event=record,
        )
        return True

    async def _commit_blocked_response(
        self,
        room_id: str,
        blocked: RoomEvent,
        *,
        max_chain_depth: int | None = None,
        room_created_at: datetime | None = None,
    ) -> None:
        """Commit a record the router blocked, and announce why.

        Shared by every blocked record a delivery set leaves: an agent not
        asked past the depth limit, a muted source's response (RFC §8.3,
        §7.5), so each is indexed and announced alike. ``max_chain_depth`` is
        the limit that stopped it when not the kit's (a discussion's, §19.7.5).
        A room that refuses writes takes none, the refusal announced (§5.1).
        One carrying ``internal``, which only the framework writes, is stored
        ``none``, as the answer it stands in for would be (§7.3, §8.5).
        A room created again since the one created at *room_created_at*
        takes none either (§13.5).
        """
        blocked = without_framework_mark(blocked)
        async with self._lock_manager.locked(room_id):
            if await self._refuses_record(room_id, blocked, room_created_at):
                return
            blocked = await self._with_thread_root(room_id, blocked)
            blocked = await self._commit_indexed(room_id, await self._scoped_record(blocked))
        if blocked.blocked_by == CHAIN_DEPTH_LIMIT:
            await self._emit_framework_event(
                "chain_depth_exceeded",
                room_id=room_id,
                event_id=blocked.id,
                channel_id=blocked.source.channel_id,
                data={
                    "chain_depth": blocked.chain_depth,
                    "max_chain_depth": max_chain_depth or self._max_chain_depth,
                },
            )
        else:
            await self._announce_blocked(
                room_id, blocked, reason=blocked.blocked_by, blocked_by=blocked.blocked_by
            )

    async def _reentry_commit_pass(
        self,
        room_id: str,
        plan: DeliveryPlan,
        result: BroadcastResult,
        cascade: DeliveryCascade,
    ) -> None:
        """Turn an executed plan's response events into fresh commit passes.

        Each response takes the room lock for ITS OWN commit (RFC §10.1 step
        14): BEFORE_BROADCAST sync hooks, atomic commit, broadcast planning —
        and its plan joins the same lane behind the trigger. The child's
        cascade unit is retained inside ``_commit_to_lane`` before the
        parent's release, so the caller's wait covers the whole chain. A
        concurrent inbound MAY commit between a trigger and its response —
        the RFC's explicit relaxation (index monotonicity and parent
        linkage, never adjacency).
        """
        if plan.injected or not result.reentry_events:
            return
        await self._commit_responses(
            room_id,
            result.reentry_events,
            plan.response_visibility,
            cascade,
            plan.context.bindings,
            room_created_at=plan.context.room.created_at,
        )

    async def _commit_responses(
        self,
        room_id: str,
        responses: list[RoomEvent],
        response_visibility: str | None,
        cascade: DeliveryCascade,
        bindings: Iterable[ChannelBinding] = (),
        *,
        room_created_at: datetime | None = None,
    ) -> None:
        """Give each buffered response its own commit pass, within the
        cascade's reentry budget (RFC §10.1 step 14, §8.3), within
        *response_visibility*, the scope of the message the cascade derives
        from (:func:`scoped`, a list read against the room's *bindings*),
        which scopes what answers it too.

        The one way a buffered response reaches the timeline, whichever pass
        produced it: a trigger's delivery set or a regeneration. The room
        that produced it is the one created at *room_created_at*: a room
        created again under its id since is another room, and the response
        finds its own gone (RFC §13.5).
        """
        for response in responses:
            reentry = without_framework_mark(scoped(response, response_visibility, bindings))
            if not cascade.consume_reentry_budget():
                await self._store_past_reentry_cap(
                    room_id, reentry, room_created_at=room_created_at
                )
                continue
            await self._run_reentry_pass(
                room_id, reentry, response_visibility, cascade, room_created_at=room_created_at
            )

    async def _store_past_reentry_cap(
        self,
        room_id: str,
        response: RoomEvent,
        *,
        channels: bool = True,
        room_created_at: datetime | None = None,
    ) -> None:
        """Store a response past the cascade's reentry budget as its BLOCKED record.

        Shared by a buffered answer and by a chained stream closed unread,
        so the cap leaves the same trace whichever way the answer came, and
        by a hook's injected event (*channels* off), which is no channel's
        and keeps its own visibility (RFC §7.3, §9.4).
        """
        logger.warning(
            "Reentry chain hit its cap, storing response as BLOCKED",
            extra={"room_id": room_id},
        )
        async with self._lock_manager.locked(room_id):
            # Same status gate as every other growth point (RFC §5.1): a
            # closed room does not take the audit record either, and says so.
            if await self._refuses_record(room_id, response, room_created_at):
                return
            record = response.model_copy(
                update={"status": EventStatus.BLOCKED, "blocked_by": "reentry_loop_cap"}
            )
            record = await self._with_thread_root(room_id, record)
            if channels:
                record = await self._scoped_record(record)
            await self._commit_indexed(room_id, record)

    async def _scoped_record(self, record: RoomEvent) -> RoomEvent:
        """*record*, stored BLOCKED in place of a channel's event, with the
        visibility its event would have been delivered with (RFC §7.3,
        §8.3): its own intersected with its source binding's, read under
        the room lock the caller holds; its own while its source is unbound.
        A reader shown it later sees no more of it than of the event."""
        binding = await self._store.get_binding(record.room_id, record.source.channel_id)
        if binding is None or binding.visibility == Visibility.ALL:
            return record
        bindings = await self._store.list_bindings(record.room_id)
        return with_committed_visibility(record, binding, bindings)

    async def _reentry_context(
        self, room_id: str, reentry: RoomEvent, room_created_at: datetime | None = None
    ) -> RoomContext | None:
        """The room's context for a reentry pass, or ``None`` when the room is
        gone, the refusal announced with a null status (RFC §8.2). A room
        created again under its id since the one created at
        *room_created_at* is gone too (§13.5)."""
        context = await self._existing_room_context(room_id)
        if context is None or _unless_created_again(context.room, room_created_at) is None:
            await self._refuse_closed_room(
                room_id, status=None, operation="reentry", event=reentry
            )
            return None
        return context

    async def _refuse_reentry(
        self, room_id: str, reentry: RoomEvent, context: RoomContext
    ) -> bool:
        """Whether the room refuses this reentry pass, the refusal announced.

        RFC §10.1 step 6 / §5.1: a reentry re-enters the locked section, so it
        meets the same status gate as any other write. The room may have been
        closed while the trigger's delivery set was executing, and an answer
        landing after ``close_room()`` records nothing, not even a BLOCKED
        row; the blocked result :meth:`_refuse_closed_room` returns is for a
        caller with someone to answer, and a pass has none. A room gone
        meanwhile was refused already, when its context could not be read
        (:meth:`_reentry_context`).
        """
        if not _refuses_writes(context.room):
            return False
        await self._refuse_closed_room(
            room_id, status=context.room.status, operation="reentry", event=reentry
        )
        return True

    async def _open_pass(
        self, room_id: str, event: RoomEvent, room_created_at: datetime | None = None
    ) -> RoomContext | None:
        """The room's context for a commit pass of *event*, read under the
        lock its pass holds, or ``None`` when the room is gone (created
        again since the one created at *room_created_at*, §13.5) or its
        status refuses the event, the refusal announced (RFC §10.1 step 6,
        §5.1)."""
        context = await self._reentry_context(room_id, event, room_created_at)
        if context is None or await self._refuse_reentry(room_id, event, context):
            return None
        return context

    async def _run_reentry_pass(
        self,
        room_id: str,
        reentry: RoomEvent,
        response_visibility: str | None,
        cascade: DeliveryCascade,
        *,
        room_created_at: datetime | None = None,
    ) -> None:
        """One response event's own commit pass, under a fresh room lock, in
        the room created at *room_created_at*; then the passes of what its
        hooks injected, once it released the lock (RFC §9.4)."""
        queued = QueuedInjections()
        async with self._lock_manager.locked(room_id):
            with section(room_id, cascade.budget, queued):
                async with observed_once_over(
                    self._hook_engine, room_id, closing=lambda: self._closed
                ) as observed:
                    await self._reentry_section(
                        room_id,
                        reentry,
                        response_visibility,
                        cascade,
                        queued,
                        observed,
                        room_created_at,
                    )
        await self._run_queued(queued, room_id, cascade)

    async def _reentry_section(
        self,
        room_id: str,
        reentry: RoomEvent,
        response_visibility: str | None,
        cascade: DeliveryCascade,
        queued: QueuedInjections,
        observed: Observed,
        room_created_at: datetime | None = None,
    ) -> None:
        """A response's locked section: its gates and its commit, the
        events its hooks inject queued on *queued*, what its chain owes its
        observers on *observed*."""
        # One read of what the lock protects (RFC §10.1 steps 6 and 12):
        # the status gate, the source's right to write and the delivery
        # plan all read this context, fresh under the lock, since
        # concurrent commits may have landed after the trigger's plan.
        context = await self._open_pass(room_id, reentry, room_created_at)
        if context is None:
            return
        # Its thread parent, the channel's or its trigger's, rooted (RFC
        # §10.1 step 8), as its hooks will read it.
        reentry = await self._with_thread_root(room_id, reentry)
        reentry, reentry_ctx = provisional(reentry, context)
        # A response's edit or delete takes step 8a as an inbound one
        # does (RFC §10.3); a refused one is logged, and nothing stored.
        check = await self._check_change(room_id, reentry)
        if check.refusal is not None:
            return

        # BEFORE_BROADCAST sync hooks, then the source's right to write
        # (RFC §10.1 steps 9 and 11): orchestration routing stamps
        # _routed_to here, and a muted or read-only agent's answer is
        # stored BLOCKED with what its hooks decided kept (§7.5 rule 3).
        decision = await self._gate_commit(
            room_id, reentry, reentry_ctx, change=check, operation="reentry", observed=observed
        )
        if isinstance(decision, _Refused):
            return
        # Its hooks may have widened it: back within the cascade's scope.
        decision = within_answer_scope(decision, response_visibility)
        if isinstance(decision, _Blocked):
            await self._store_blocked(room_id, decision, queued)
            return
        await self._commit_reentry(room_id, decision, response_visibility, cascade, queued)

    def _reentry_plan_factory(
        self,
        ready: _Ready,
        response_visibility: str | None,
        mutation_hook: tuple[HookTrigger, RoomEvent] | None,
    ) -> Callable[[RoomEvent], DeliveryPlan | None]:
        """The plan builder of a response its gates accepted, called on the
        committed event: its delivery set, with its hooks' tasks and
        observations for after delivery, and the mutation trigger of an edit
        or a delete (RFC §10.3), delivered with the target it changed. What
        answers the response is kept within both *response_visibility*, the
        scope of the message its cascade derives from, at any depth, and the
        response's own (RFC §5.12): neither widens the other. A detached
        source has no delivery set: its plan, if any, fires the trigger."""
        binding = ready.source_binding
        context = with_target(ready.context, mutation_hook[1] if mutation_hook else None)
        if binding is None:
            return lambda committed: mutation_plan(
                committed, committed_in(context, committed), mutation_hook
            )
        router = self._get_router()

        def factory(committed: RoomEvent) -> DeliveryPlan:
            child = router.plan(committed, binding, committed_in(context, committed))
            child.response_visibility = narrower_scope(
                response_visibility, committed.response_visibility, context.bindings
            )
            child.hook_tasks = list(ready.sync_result.tasks)
            child.hook_observations = list(ready.sync_result.observations)
            child.mutation_hook = mutation_hook
            child.change_target = ready.edit_delete_target
            return child

        return factory

    async def _commit_reentry(
        self,
        room_id: str,
        ready: _Ready,
        response_visibility: str | None,
        cascade: DeliveryCascade,
        queued: QueuedInjections,
    ) -> None:
        """Commit a response its gates accepted and lane its delivery (RFC
        §10.1 step 12), under the lock its pass holds; the events its hooks
        injected are queued on *queued*."""
        reentry, binding = ready.event, ready.source_binding
        sync_result, context = ready.sync_result, ready.context
        # An edit's or a delete's target, written in the response's own
        # commit (RFC §10.3, §14.3).
        target, mutation_hook = target_update(reentry, ready.edit_delete_target)
        reentry = narrowed_to_target(reentry, target, context.bindings)

        # Commit the response before the events its hooks injected, which
        # run their passes once its section released the lock (RFC §9.4):
        # the response causes the injection, so it takes the lower index.
        stored = await self._commit_to_lane(
            room_id,
            reentry.model_copy(update={"status": EventStatus.DELIVERED}),
            cascade,
            self._reentry_plan_factory(ready, response_visibility, mutation_hook),
            target=target,
        )
        if binding is None:
            # A detached source has no delivery plan. Keep its timeline
            # response, but only after the same filtering and side effects
            # as a response whose source is still attached.
            await self._persist_side_effects(
                room_id,
                sync_result.tasks,
                sync_result.observations,
                stored or reentry,
                context,
            )
        if stored is not None:
            cascade.response_events.append(stored)
        queued.add(sync_result.injected_events, stored or reentry)


def provisional(event: RoomEvent, context: RoomContext) -> tuple[RoomEvent, RoomContext]:
    """*event* at the index the room would give it, and *context* with it as
    the newest event: what a pass's hooks read, as on the main inbound path.
    The authoritative index is assigned at commit."""
    event = event.model_copy(update={"index": context.room.event_count})
    return event, with_history_tail(context, [*context.recent_events, event], _RECENT_EVENTS_LIMIT)


def record_buffered_reply(
    cascade: DeliveryCascade, channel_id: str, output: ChannelOutput, *, root: bool
) -> None:
    """Merge a buffered reply's record into the caller's, final once the
    channel returned. A reply to the caller's own event (*root*), not to an
    answer, puts its end under its channel in ``turns``, read off its record
    or else its last message (RFC §6.4)."""
    merge_channel_record(cascade.response_metadata, output.response_metadata)
    if root:
        add_turn_entry(cascade.response_metadata, channel_id, reply_turn_entry(output))


def _log_partial_failure(result: BroadcastResult, total: int, room_id: str, event_id: str) -> None:
    """Sum up a delivery set's failures in one line, unless every one is an
    expected end or a failure its own turn already reported
    (:func:`needs_reporting`): such a set has nothing left to warn of."""
    if not any(needs_reporting(result.errors_exc.get(ch)) for ch in result.errors):
        return
    logger.warning(
        "Partial broadcast failure: %d/%d channels failed",
        len(result.errors),
        total,
        extra={
            "room_id": room_id,
            "event_id": event_id,
            "failed_channels": list(result.errors.keys()),
        },
    )
