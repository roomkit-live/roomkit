"""Reserve proactive voice injections and report their submission boundary."""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import logging
from collections.abc import Callable, Generator
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, Any

from roomkit.channels._instruction import REPORT_RECORD, mark_report
from roomkit.channels._mark_copies import compile_mark_patterns, without_mark_copies
from roomkit.channels._runtime_record import delivering
from roomkit.core._publication_keys import publication_key, publishing
from roomkit.core._reentrance import answers_past_limit, chain_floor
from roomkit.models.channel import ChannelBinding
from roomkit.models.delivery import (
    DeliveryError,
    DeliveryOutcome,
    injection_record,
    is_silent_report,
)
from roomkit.models.enums import Access, EventType, RoomStatus, Visibility
from roomkit.models.event import TextContent
from roomkit.models.voice_delivery import VoiceDeliveryRecord
from roomkit.voice.base import VoiceSessionState
from roomkit.voice.realtime.injection import VoiceInjectionResult

if TYPE_CHECKING:
    from roomkit.core.delivery import DeliveryContext
    from roomkit.core.framework import RoomKit

logger = logging.getLogger("roomkit.delivery.voice")
_SEVERITY = {"sent": 0, "blocked": 1, "unavailable": 2, "failed": 3, "unknown": 4}


def active_sessions(channel: Any, room_id: str) -> list[Any]:
    return [s for s in channel.get_room_sessions(room_id) if s.state != VoiceSessionState.ENDED]


_INJECTED_DELIVERY: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "roomkit_injected_delivery", default=False
)
"""Whether the current task delivers a hook-injected event (RFC §9.4)."""

_DEPTH_TAKEN: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "roomkit_voice_depth_taken", default=False
)
"""Whether the text the current task injects carries a depth already taken
where it was decided: a delivery's, as ``deliver()`` was called (RFC §8.3)."""


@contextmanager
def delivering_injected() -> Generator[None]:
    """Scope the delivery of a hook-injected event (RFC §9.4): it asks no
    agent, so a transport hosting a model takes it silently."""
    token = _INJECTED_DELIVERY.set(True)
    try:
        yield
    finally:
        _INJECTED_DELIVERY.reset(token)


def injection_silent(binding: ChannelBinding) -> bool:
    """Whether text injected into a realtime host's model under *binding* asks
    no answer: a muted, output-muted or unwritable binding withholds the
    model's response, its context still taking the text (RFC §7.2, §7.5),
    and so does the delivery of an event a hook injected, which asks no
    agent (§9.4)."""
    return (
        binding.muted or binding.output_muted or not binding.can_write or _INJECTED_DELIVERY.get()
    )


def injection_depth(chain_depth: int) -> int:
    """The depth a text injected into a realtime host's model now carries:
    *chain_depth*, or the depth of the work it is injected from (a turn, a
    tool call, a hook's body) when that is deeper, whatever the caller
    passed, as a delivery's (RFC §8.3). An observer that tells the model
    something at each of its tool calls then ends at the limit too. A
    delivery's depth was taken as ``deliver()`` was called, and stays: a
    worker or a shared queue's drain may run it in another caller's work.
    That depth is the delivery's own injection's, read once: a hook the
    injection fires copies the context, and its own injection takes its
    body's depth."""
    if _DEPTH_TAKEN.get():
        _DEPTH_TAKEN.set(False)
        return chain_depth
    return max(chain_depth, chain_floor())


def held_at_the_limit(kit: RoomKit | None, chain_depth: int) -> bool:
    """Whether text *chain_depth* deep enters a realtime host's model
    silently because the model's answer would reach *kit*'s
    ``max_chain_depth``: past it the model is not asked, as an agent is not
    (RFC §8.3), whatever brings the text. Logged, since nothing else says
    why the model kept quiet."""
    if kit is None or not answers_past_limit(chain_depth, kit._max_chain_depth):
        return False
    logger.info(
        "A text %d deep enters the model's session silently: its answer would reach "
        "max_chain_depth (%d)",
        chain_depth,
        kit._max_chain_depth,
    )
    return True


def _text_bytes(text: str) -> bytes:
    """*text* to hash, a lone surrogate as it is: no UTF-8 holds one, and
    ``UnicodeEncodeError`` would carry the whole text in its arguments
    (RMK-2570)."""
    return text.encode("utf-8", "surrogatepass")


def _record(ctx: DeliveryContext, channel_id: str, session_id: str) -> VoiceDeliveryRecord:
    assert ctx.idempotency_key is not None
    return VoiceDeliveryRecord(
        room_id=ctx.room_id,
        channel_id=channel_id,
        session_id=session_id,
        idempotency_key=ctx.idempotency_key,
        content_hash=hashlib.sha256(_text_bytes(ctx.content)).hexdigest(),
    )


def _lock_key(record: VoiceDeliveryRecord) -> str:
    digest = hashlib.sha256(_text_bytes(f"{record.room_id}:{record.key_hash}")).hexdigest()
    return f"voice-delivery:{digest}"


def _unknown(reason: str, error: Exception | None = None) -> DeliveryOutcome:
    return DeliveryOutcome(
        status="unknown",
        reason=reason,
        error=DeliveryError(code=reason, message=str(error) if error else reason, retryable=False),
    )


def _not_sent(
    reason: str, error: Exception | None = None, *, retryable: bool = True
) -> DeliveryOutcome:
    return DeliveryOutcome(
        status="failed",
        reason=reason,
        error=DeliveryError(
            code=reason, message=str(error) if error else reason, retryable=retryable
        ),
    )


def _replay(stored: VoiceDeliveryRecord, request: VoiceDeliveryRecord) -> DeliveryOutcome | None:
    if stored.content_hash != request.content_hash:
        return DeliveryOutcome(status="blocked", reason="voice_idempotency_conflict")
    if stored.retryable:
        return None
    outcome = stored.outcome or _unknown("voice_delivery_unresolved")
    return outcome.model_copy(deep=True, update={"duplicate": True})


def _aggregate(outcomes: dict[str, DeliveryOutcome]) -> DeliveryOutcome:
    worst = max(outcomes.values(), key=lambda item: _SEVERITY[item.status])
    return worst.model_copy(
        deep=True,
        update={
            "session_outcomes": outcomes,
            "session_ids": [sid for sid, item in outcomes.items() if item.status == "sent"],
            "duplicate": all(item.duplicate for item in outcomes.values()),
        },
    )


async def replay_explicit_session(ctx: DeliveryContext) -> DeliveryOutcome | None:
    """Known results do not require a session to remain active."""
    if ctx.idempotency_key is None or ctx.session_id is None or ctx.channel_id is None:
        return None
    record = _record(ctx, ctx.channel_id, ctx.session_id)
    try:
        async with ctx.kit._lock_manager.locked(_lock_key(record)):
            stored = await ctx.kit.store.get_voice_delivery(ctx.room_id, record.key_hash)
            outcome = _replay(stored, record) if stored is not None else None
            return _aggregate({ctx.session_id: outcome}) if outcome is not None else None
    except NotImplementedError:
        return DeliveryOutcome(status="blocked", reason="voice_idempotency_unsupported")
    except Exception as exc:
        return _not_sent("voice_reservation_read_failed", exc)


async def _validate(
    channel: Any, session: Any, ctx: DeliveryContext
) -> tuple[bool, DeliveryOutcome | None]:
    bindings = await ctx.kit.store.list_bindings(ctx.room_id)
    room = await ctx.kit.store.get_room(ctx.room_id)
    binding = next((b for b in bindings if b.channel_id == channel.channel_id), None)
    if room is None or binding is None or ctx.kit.get_channel(channel.channel_id) is not channel:
        return False, DeliveryOutcome(
            status="unavailable",
            reason="channel_unavailable",
            unavailable_targets=[channel.channel_id],
            error=DeliveryError(code="channel_unavailable", message="Channel unavailable"),
        )
    if room.status in (RoomStatus.CLOSED, RoomStatus.ARCHIVED):
        return False, DeliveryOutcome(status="blocked", reason="room_closed")
    if binding.access in (Access.WRITE_ONLY, Access.NONE):
        return False, DeliveryOutcome(status="blocked", reason="channel_cannot_read")
    if not any(session is active for active in active_sessions(channel, ctx.room_id)):
        return False, DeliveryOutcome(
            status="unavailable",
            reason="voice_session_replaced",
            error=DeliveryError(code="voice_session_replaced", message="Pinned session changed"),
        )
    return injection_silent(binding), None


_INJECTION_OUTCOMES: dict[str, Callable[[VoiceInjectionResult, str], DeliveryOutcome]] = {
    "sent": lambda result, sid: DeliveryOutcome(status="sent", session_ids=[sid]),
    "not_sent": lambda result, sid: _not_sent(
        result.reason or "voice_injection_not_sent", retryable=result.retryable
    ),
    "unknown": lambda result, sid: _unknown(result.reason or "voice_injection_unknown"),
}


def _reported(result: VoiceInjectionResult | None, session_id: str) -> DeliveryOutcome:
    if not isinstance(result, VoiceInjectionResult):
        return _unknown("voice_acceptance_unreported")
    return _INJECTION_OUTCOMES[result.status](result, session_id)


async def _persist(
    ctx: DeliveryContext,
    record: VoiceDeliveryRecord | None,
    outcome: DeliveryOutcome,
) -> DeliveryOutcome:
    if record is None:
        return outcome
    try:
        completed = record.model_copy(update={"outcome": outcome})
        if not await ctx.kit.store.complete_voice_delivery(completed):
            return _unknown("voice_reservation_owner_changed")
    except Exception as exc:
        logger.warning("Could not persist voice delivery outcome", exc_info=True)
        return _unknown("voice_outcome_not_persisted", exc)
    return outcome


async def _submit(
    channel: Any,
    session: Any,
    ctx: DeliveryContext,
    record: VoiceDeliveryRecord | None,
) -> DeliveryOutcome:
    started = False
    try:
        # Storage may have yielded since the initial target selection. This
        # check is immediately before the provider call, with no intervening IO.
        silent, refusal = await _validate(channel, session, ctx)
        if refusal is not None:
            return await _persist(ctx, record, refusal)
        started = True
        # An instruction directs the model; content is what someone said; a
        # report is an event the model judges, the event intent (§12.4).
        role = "system" if ctx.instruction else "user"
        text, written_by = ctx.content, ctx.runtime_record
        if ctx.report is not None:
            # A reported event: marked as one, what it says in a block of its
            # own, its copies of the runtime's marks replaced as it is
            # written (RFC §12.4, A reported event).
            await compile_mark_patterns()
            role = "event"
            text = mark_report(without_mark_copies(ctx.content), ctx.report)
            written_by = REPORT_RECORD
        token = _DEPTH_TAKEN.set(True)
        try:
            # The runtime's own text (a hand-back, a report's mark) was cleaned
            # as it was written: the injection keeps its marks (RFC §6.4).
            with delivering(written_by):
                result = (
                    await channel.inject_text(session, text, role=role, silent=True)
                    if silent
                    else await channel.inject_text(
                        session, text, role=role, chain_depth=ctx.chain_depth
                    )
                )
        finally:
            _DEPTH_TAKEN.reset(token)
        outcome = _reported(result, session.id)
        if outcome.status == "sent" and not any(
            session is active for active in active_sessions(channel, ctx.room_id)
        ):
            outcome = _unknown("voice_session_changed_during_submission")
    except asyncio.CancelledError:
        outcome = (
            _unknown("voice_submission_cancelled")
            if started
            else _not_sent("voice_cancelled_before_submission")
        )
        await _persist(ctx, record, outcome)
        raise
    except Exception as exc:
        outcome = (
            _unknown("voice_submission_unknown", exc)
            if started
            else _not_sent("voice_preflight_failed", exc)
        )
    return await _persist(ctx, record, outcome)


async def _deliver_session(channel: Any, session: Any, ctx: DeliveryContext) -> DeliveryOutcome:
    record = (
        _record(ctx, channel.channel_id, session.id) if ctx.idempotency_key is not None else None
    )
    lock = ctx.kit._lock_manager.locked(_lock_key(record)) if record is not None else nullcontext()
    async with lock:
        if record is not None:
            try:
                stored = await ctx.kit.store.get_voice_delivery(ctx.room_id, record.key_hash)
                previous = _replay(stored, record) if stored is not None else None
                if previous is not None:
                    return previous
                # Preflight refusal does not reserve a key or call a provider.
                _, refusal = await _validate(channel, session, ctx)
                if refusal is not None:
                    return refusal
                claimed = await ctx.kit.store.claim_voice_delivery(record)
                if claimed.attempt_id != record.attempt_id:
                    return _replay(claimed, record) or _unknown("voice_reservation_contended")
            except NotImplementedError:
                return DeliveryOutcome(status="blocked", reason="voice_idempotency_unsupported")
            except Exception as exc:
                return _not_sent("voice_reservation_failed", exc)
        return await _submit(channel, session, ctx, record)


async def deliver_to_realtime_voice(channel: Any, ctx: DeliveryContext) -> DeliveryOutcome:
    """Inject selected sessions once per key, retaining every target's outcome.
    A report is first recorded in the room, and injected unless its hooks
    blocked it or made it silent (RFC §22.1, Report delivery)."""
    sessions = ctx._voice_sessions
    if sessions is None:
        sessions = active_sessions(channel, ctx.room_id)
    if not sessions:
        return DeliveryOutcome(status="unavailable", reason="voice_session_unavailable")
    if ctx.report is not None:
        recorded = await _record_report(channel, ctx)
        if recorded is not None:
            return recorded
    outcomes = {}
    for session in sessions:
        outcomes[session.id] = await _deliver_session(channel, session, ctx)
    return _aggregate(outcomes)


async def _record_report(channel: Any, ctx: DeliveryContext) -> DeliveryOutcome | None:
    """Commit the report a realtime delivery injects to the room, before the
    injection (RFC §22.1, Report delivery): a REPORT the framework writes on
    *channel*, shown to the room's transports alone, the session being the
    agent told. The outcome that ends the delivery there, a refusal or a
    silent report's, which is shown and never injected; ``None`` to inject.
    A keyed delivery records under its publication key, so a replay records
    nothing twice and goes on to its sessions' own replay."""
    key = ctx.idempotency_key
    stored = publication_key(key) if key else None
    message = injection_record(
        channel_id=channel.channel_id,
        event_type=EventType.REPORT,
        content=TextContent(body=ctx.content),
        metadata=ctx.metadata or {},
        report=ctx.report,
        silent=ctx.silent,
        visibility=Visibility.TRANSPORT,
        idempotency_key=stored,
        chain_depth=ctx.chain_depth,
    )
    with publishing(stored):
        result = await ctx.kit.process_inbound(message, room_id=ctx.room_id)
    if result.blocked:
        if result.duplicate:
            return None
        return DeliveryOutcome(status="blocked", reason=result.reason or "report_blocked")
    if result.event is not None and is_silent_report(result.event):
        return DeliveryOutcome(status="sent")
    return None
