"""Reasoning delegation for RealtimeVoiceChannel (RFC §12.4.1).

When a model hands reasoning or tool use to a backend, the provider announces it through
``on_delegation``. This mixin turns every announcement into
``ON_REALTIME_DELEGATION`` and serves the integrator-side ones through the
channel's :class:`~roomkit.voice.realtime.reasoning.ReasoningBackend`: it keeps
the transcript ledger the backend reads, returns every output through
``submit_delegation_output``, answers a backend that fails or says nothing
with a spoken fallback, and runs the backend's tool calls through the same
pre-execution gate as any realtime tool call.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import weakref
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast
from uuid import uuid4

from roomkit.channels._mark_copies import compile_mark_patterns, without_mark_copies
from roomkit.channels._realtime_context import carry_calls, carrying_task
from roomkit.channels._realtime_host_hooks import (
    FALLBACK_NO_BACKEND,
    FALLBACK_NO_OUTPUT,
    FALLBACK_TIMEOUT,
    fire_delegation,
    speak_fallback,
)
from roomkit.channels._realtime_tool_calls import RealtimeToolCall
from roomkit.channels._realtime_tool_executor import (
    SESSION_ENDED,
    ToolCallHost,
    cancelled_outcome,
    report_cancelled_call,
    report_failed_call,
    report_served_elsewhere,
    run_tool_call,
)
from roomkit.core._failure_log import log_failure, needs_reporting
from roomkit.core._fallback import FALLBACK_FAILED
from roomkit.core.task_utils import shielded
from roomkit.telemetry.base import SpanKind
from roomkit.telemetry.context import reset_span
from roomkit.tools._execution import session_schedule
from roomkit.tools._outcome import OutcomeKind, ToolOutcome
from roomkit.tools.result import result_text
from roomkit.voice.base import VoiceSession, VoiceSessionState
from roomkit.voice.realtime.reasoning import (
    ReasoningBackend,
    ReasoningRequest,
    ToolCallResult,
    TranscriptLine,
    model_call_id,
)

if TYPE_CHECKING:
    from roomkit.channels._session_ending import SessionEndings
    from roomkit.core.framework import RoomKit
    from roomkit.voice.realtime.provider import RealtimeVoiceProvider

logger = logging.getLogger("roomkit.channels.realtime_voice")


class RealtimeDelegationHost(Protocol):
    """Contract: capabilities a host class must provide for RealtimeDelegationMixin.

    Attributes provided by the host's ``__init__``:
        _state_lock: Guards mutable per-session state from concurrent access.
        _session_rooms: Maps session IDs to room IDs.
        _session_tools: Resolved declared tool catalogue per session.
        _framework: The RoomKit framework instance (or None).
        _provider: The realtime voice provider.
        _reasoning_backend: The integrator-side backend, or None.
        _reasoning_timeout_s: Bound on one delegation's run.
        _transcript_ledger: Per-session ``[role, text]`` fragments since the
            previous delegation.
        _handovers: Per-session state for handing caller requests to the backend.
        _pending_delegations: Delegation ids still running, per session.
        channel_id: The channel identifier.

    Cross-mixin methods (implemented elsewhere in the MRO):
        _track_task, _rt_span_ctx, _update_idle_event,
        _access_cause, _door_exempt,
        _refresh_session_policies, _open_tool_call, _close_tool_call,
        _tool_call_span,
        and the executor's host steps.
    """

    _state_lock: threading.Lock
    _session_rooms: dict[str, str]
    _session_tools: dict[str, list[dict[str, Any]]]
    _framework: RoomKit | None
    _provider: RealtimeVoiceProvider
    _reasoning_backend: ReasoningBackend | None
    _reasoning_timeout_s: float
    _transcript_ledger: dict[str, list[list[str]]]
    _handovers: dict[str, BackendHandoverState]
    _pending_delegations: dict[str, set[str]]
    channel_id: str

    def _track_task(self, loop: Any, coro: Any, *, name: str) -> Any: ...

    def _rt_span_ctx(self, session_id: str) -> tuple[Any, Any]: ...

    def _update_idle_event(self, session_id: str) -> None: ...

    def _expect_provider_output(self, session_id: str) -> None: ...
    def _withdraw_provider_output(self, session_id: str) -> None: ...


class RealtimeDelegationMixin:
    """Reasoning-delegation handling for :class:`RealtimeVoiceChannel`.

    Host contract: :class:`RealtimeDelegationHost`.
    """

    _state_lock: threading.Lock
    _session_rooms: dict[str, str]
    _session_tools: dict[str, list[dict[str, Any]]]
    _session_catalogue: Any  # cross-mixin (RealtimeToolsMixin)
    _session_answer: Any  # cross-mixin (RealtimeTranscriptionMixin)
    _framework: RoomKit | None
    _provider: RealtimeVoiceProvider
    _endings: SessionEndings
    _reasoning_backend: ReasoningBackend | None
    _reasoning_timeout_s: float
    _transcript_ledger: dict[str, list[list[str]]]
    _handovers: dict[str, BackendHandoverState]
    _pending_delegations: dict[str, set[str]]
    channel_id: str

    _track_task: Any  # see RealtimeDelegationHost — cross-mixin
    _rt_span_ctx: Any  # see RealtimeDelegationHost — cross-mixin
    _fire_session_error_hook: Any  # see RealtimeResponseMixin
    _expect_provider_output: Any
    _withdraw_provider_output: Any
    _update_idle_event: Any  # see RealtimeDelegationHost — cross-mixin
    _access_cause: Any  # see RealtimeToolsMixin
    _door_exempt: Any  # see RealtimeToolGateMixin
    _refresh_session_policies: Any  # see RealtimeToolGateMixin
    _read_participant_role: Any  # see RealtimeToolGateMixin
    _open_tool_call: Any  # see RealtimeToolsMixin
    _close_tool_call: Any  # see RealtimeToolsMixin
    _tool_calls: Any  # see RealtimeToolsMixin
    _tool_call_span: Any  # see RealtimeToolsMixin

    # -----------------------------------------------------------------
    # Transcript ledger
    # -----------------------------------------------------------------

    def _on_transcript_fragment(
        self, session: VoiceSession, text: str, role: str, is_final: bool
    ) -> None:
        """Second transcription callback: keep the ledger a backend will read.

        The provider makes the caller's words available as partial deltas.
        A delegation can land before the turn that caused it is declared final
        — so the ledger is fed from partials, merging consecutive fragments
        of one speaker, and finals are left out (they repeat the deltas).
        """
        if is_final or not text or role not in ("user", "assistant"):
            return
        with self._state_lock:
            ledger = self._transcript_ledger.setdefault(session.id, [])
            if ledger and ledger[-1][0] == role:
                ledger[-1][1] += text
            elif text.strip():
                ledger.append([role, text.lstrip()])

    def _take_transcript(self, session_id: str) -> list[TranscriptLine]:
        """Hand over what was recorded since the previous delegation."""
        with self._state_lock:
            taken = self._transcript_ledger.pop(session_id, [])
        lines: list[TranscriptLine] = []
        for role, text in taken:
            kind: Literal["user", "assistant"] = "user" if role == "user" else "assistant"
            if text.strip():
                lines.append(TranscriptLine(role=kind, text=text.strip()))
        return lines

    # -----------------------------------------------------------------
    # Delegation callback
    # -----------------------------------------------------------------

    def _on_provider_delegation(
        self, session: VoiceSession, delegation_id: str, target: str
    ) -> Any:
        """Provider callback: the model handed work to a backend."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if session.state == VoiceSessionState.ENDED:
            return
        logger.info(
            "Reasoning delegation %s to the %s backend (session %s)",
            delegation_id,
            target,
            session.id,
        )
        self._endings.answered(session.id)
        # The delegation belongs to the model's answer, read as it arrives.
        depth = self._session_answer(session.id)
        self._track_task(
            loop,
            self._fire_delegation_hook(session, delegation_id, target, depth),
            name=f"rt_delegation_hook:{session.id}:{delegation_id}",
        )
        if target != "integrator":
            return
        if self._reasoning_backend is None:
            self._track_task(
                loop,
                self._decline_delegation(session, delegation_id),
                name=f"rt_delegation:{session.id}:{delegation_id}",
            )
            return
        handover = self._take_handover(session)
        self._begin_delegation(session.id, delegation_id)
        task = self._track_task(
            loop,
            self._serve_delegation_under_session(session, delegation_id, handover),
            name=f"rt_delegation:{session.id}:{delegation_id}",
        )
        task.add_done_callback(lambda _: self._finish_delegation(session.id, delegation_id))

    def _begin_delegation(self, session_id: str, delegation_id: str) -> None:
        with self._state_lock:
            self._pending_delegations.setdefault(session_id, set()).add(delegation_id)
        self._update_idle_event(session_id)

    def _finish_delegation(self, session_id: str, delegation_id: str) -> None:
        with self._state_lock:
            pending = self._pending_delegations.get(session_id)
            if pending is not None:
                pending.discard(delegation_id)
        self._endings.answered(session_id)
        self._update_idle_event(session_id)

    async def _fire_delegation_hook(
        self, session: VoiceSession, delegation_id: str, target: str, chain_depth: int
    ) -> None:
        """Announce the delegation to ON_REALTIME_DELEGATION (RFC §12.4.1), at
        the depth of the answer that issued it."""
        with self._state_lock:
            room_id = self._session_rooms.get(session.id)
        _, _tok = self._rt_span_ctx(session.id)
        try:
            await fire_delegation(
                self._framework, room_id, session, delegation_id, target, chain_depth=chain_depth
            )
        finally:
            if _tok is not None:
                reset_span(_tok)

    # -----------------------------------------------------------------
    # Serving the integrator backend
    # -----------------------------------------------------------------

    async def _decline_delegation(self, session: VoiceSession, delegation_id: str) -> None:
        """No backend configured: say so, or the model waits for nothing."""
        logger.warning(
            "Delegation %s declined: no available integrator backend on channel %s (session %s)",
            delegation_id,
            self.channel_id,
            session.id,
        )
        await self._fallback(session, delegation_id, FALLBACK_NO_BACKEND)

    async def _serve_delegation_under_session(
        self, session: VoiceSession, delegation_id: str, handover: _Handover
    ) -> None:
        """Serve a delegation under its session's span: the backend's own turn
        is traced as part of the session, and this task holds the calls its
        backend makes (an ending one of them causes spares it)."""
        carry_calls()
        _, token = self._rt_span_ctx(session.id)
        try:
            await self._serve_delegation(session, delegation_id, handover)
        finally:
            if token is not None:
                reset_span(token)

    async def _serve_delegation(
        self, session: VoiceSession, delegation_id: str, handover: _Handover
    ) -> None:
        backend = self._reasoning_backend
        if backend is None:
            return
        answered = False

        async def _relay() -> None:
            nonlocal answered
            request = await self._prepare_handover(session, delegation_id, handover)
            async for output in backend.run(request):
                if session.state == VoiceSessionState.ENDED:
                    return
                # A model wrote it, quoting what its tools returned: a copy of
                # a runtime mark in it is replaced (RFC §6.4), the patterns
                # compiled when the request was built.
                text = without_mark_copies(output.text.strip())
                if not text:
                    continue
                answered = True
                if output.spoken:
                    self._expect_provider_output(session.id)
                await self._provider.submit_delegation_output(
                    session, delegation_id, text, spoken=output.spoken
                )

        try:
            token = session_schedule.set(self._tool_calls.schedule)
            try:
                await asyncio.wait_for(_relay(), timeout=self._reasoning_timeout_s)
            finally:
                session_schedule.reset(token)
        except _MissingCallerQuestionError:
            await self._fallback(session, delegation_id, "Please repeat your question.")
        except TimeoutError:
            # The channel's bound, an expected end as a turn's deadline is:
            # spoken, logged, no ON_ERROR (RFC §12.4.1).
            logger.warning(
                "Delegation %s exceeded %.0fs (session %s)",
                delegation_id,
                self._reasoning_timeout_s,
                session.id,
            )
            await self._fallback(session, delegation_id, FALLBACK_TIMEOUT)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._backend_failed(session, delegation_id, exc, backend)
        else:
            if not answered:
                logger.warning(
                    "Delegation %s produced no output (session %s)", delegation_id, session.id
                )
                await self._fallback(session, delegation_id, FALLBACK_NO_OUTPUT)
            else:
                logger.info("Delegation %s served (session %s)", delegation_id, session.id)

    async def _backend_failed(
        self,
        session: VoiceSession,
        delegation_id: str,
        exc: Exception,
        backend: ReasoningBackend,
    ) -> None:
        """Answer a delegation whose backend raised: logged, reported to
        ON_ERROR once as a room turn's failure is, then the spoken fallback
        (RFC §12.4.1). A turn its cap, deadline or budget cut is an expected
        end and fires none."""
        log_failure(logger, exc, f"Delegation {delegation_id} (session {session.id})")
        if needs_reporting(exc):
            await self._fire_session_error_hook(
                session,
                error=str(exc),
                error_type=type(exc).__name__,
                category="reasoning",
                provider=type(backend).__name__,
            )
        await self._fallback(session, delegation_id, FALLBACK_FAILED)

    def _take_handover(self, session: VoiceSession) -> _Handover:
        """Capture the transcript before another callback can deliver new words."""
        with self._state_lock:
            room_id = self._session_rooms.get(session.id) or session.room_id
            state = self._handovers.setdefault(session.id, BackendHandoverState())
        state.pending.extend(self._take_transcript(session.id))
        return _Handover(state, state.consumed + len(state.pending), room_id)

    async def _prepare_handover(
        self, session: VoiceSession, delegation_id: str, handover: _Handover
    ) -> ReasoningRequest:
        # A continuation may arrive while the first request is still reading
        # the caller's role. Only a request delivered to the backend counts.
        state = handover.state
        async with state.lock:
            count = handover.through - state.consumed
            lines = state.pending[:count]
            if not state.consumed and not any(line.role == "user" for line in lines):
                raise _MissingCallerQuestionError
            request = await self._reasoning_request(
                session, delegation_id, handover.room_id, lines, first=not state.consumed
            )
            if session.state == VoiceSessionState.ENDED:
                raise asyncio.CancelledError
            del state.pending[:count]
            state.consumed = handover.through
            return request

    async def _reasoning_request(
        self,
        session: VoiceSession,
        delegation_id: str,
        room_id: str | None,
        lines: list[TranscriptLine],
        *,
        first: bool,
    ) -> ReasoningRequest:
        """What the backend receives for one delegation: what it took when
        handed over, the session's catalogue, and the door to its tools.

        The catalogue follows the participant's role and the room's agent as
        they stand when the backend is handed the delegation, as the gate
        reads them at each call; their read runs inside the delegation's
        bound, so one that fails is answered by its spoken fallback
        (RFC §12.4.1).
        """
        await self._refresh_session_policies(session, room_id)
        role = await self._read_participant_role(room_id, session.participant_id)
        transcript = await _without_mark_copies(lines)
        return ReasoningRequest(
            session=session,
            delegation_id=delegation_id,
            transcript=transcript,
            first=first,
            participant_role=role,
            tools=self._backend_catalogue(session.id),
            unavailable=self._backend_unavailable(session.id),
            execute_tool=lambda name, arguments: self._execute_backend_tool(
                session, delegation_id, name, arguments
            ),
            execute_tool_call=lambda name, arguments: self._execute_backend_tool_call(
                session, delegation_id, name, arguments
            ),
            report_refusal=partial(self._report_backend_refusal, session, delegation_id),
            report_call=partial(self._report_backend_call, session, delegation_id),
        )

    def _backend_catalogue(self, session_id: str) -> list[dict[str, Any]]:
        """The session's tools a backend may call: none its policy denies or a
        skill gates, read as its door's gate reads them (nothing of the
        channel's own escapes), so a tool the backend is offered is one it
        may call."""
        with self._state_lock:
            declared = session_id in self._session_tools
        tools = self._session_catalogue(session_id) if declared else []
        exempt = self._door_exempt(False)
        return [
            dict(t)
            for t in tools
            if self._access_cause(str(t.get("name", "")), session_id, exempt) is None
        ]

    def _backend_unavailable(self, session_id: str) -> dict[str, str]:
        """The session's tools a backend is not offered, each with the refusal
        its call reads: the policy's, or a skill's worded for a model that
        cannot activate one (RFC §21.1)."""
        with self._state_lock:
            declared = session_id in self._session_tools
        names = (str(t.get("name", "")) for t in self._session_catalogue(session_id))
        exempt = self._door_exempt(False)
        causes = {
            name: self._access_cause(name, session_id, exempt, can_activate=False)
            for name in names
            if declared
        }
        return {name: cause for name, cause in causes.items() if name and cause is not None}

    async def _fallback(self, session: VoiceSession, delegation_id: str, text: str) -> None:
        """One spoken output, so the model does not wait for an answer that
        never comes; one not sent is not waited for."""
        self._expect_provider_output(session.id)
        if not await speak_fallback(self._provider, session, delegation_id, text):
            self._withdraw_provider_output(session.id)

    # -----------------------------------------------------------------
    # Backend tool calls go through the channel gate
    # -----------------------------------------------------------------

    async def _execute_backend_tool(
        self,
        session: VoiceSession,
        delegation_id: str,
        name: str,
        arguments: dict[str, Any],
    ) -> str:
        """A backend's tool call, as the text its model reads (``execute_tool``)."""
        done = await self._execute_backend_tool_call(session, delegation_id, name, arguments)
        return done.text

    async def _execute_backend_tool_call(
        self,
        session: VoiceSession,
        delegation_id: str,
        name: str,
        arguments: dict[str, Any],
    ) -> ToolCallResult:
        """Run a backend's tool call as the framework runs any realtime tool call.

        Same gate (declared catalogue, tool policy, skill gating, argument
        schema, ``BEFORE_TOOL_USE``), the same serving, ON_TOOL_CALL and
        bound; the one difference is where the outcome goes — back to the
        backend model, with whether it failed, not to the provider (RFC §12.4.1).
        """
        await _no_call_after_own_ending()
        # Under the id the backend's model gave it, as its other reports are
        # (RFC §9.3). Read as a provider's call is: one naming no tool is
        # refused before the gate (RFC §12.4).
        call_id = _backend_call_id(delegation_id, model_call_id())
        call = RealtimeToolCall.from_provider(
            session, call_id, name, arguments, chain_depth=self._session_answer(session.id)
        )
        # The task serving the call, and the delegation's that holds it: a
        # call that ends its own session is not taken for one the session's
        # end interrupted, nor cut with its delegation (RFC §12.4).
        call.task = asyncio.current_task()
        call.carrier = carrying_task()
        outcome = await self._run_backend_call(call, delegation_id)
        logger.info(
            "Backend tool %s %s (delegation %s, session %s)",
            name,
            outcome.kind,
            delegation_id,
            session.id,
        )
        _end_delegation_after(call)
        return ToolCallResult(
            result_text(outcome.result),
            is_error=outcome.failed,
            refused=outcome.kind is OutcomeKind.REFUSED,
        )

    async def _run_backend_call(self, call: RealtimeToolCall, delegation_id: str) -> ToolOutcome:
        """Serve a backend's *call* on the books, its outcome. An ending's cut
        of this call alone, its delegation running on, is the call's
        cancelled outcome (:func:`_take_back_ending_cut`)."""
        self._open_tool_call(call)
        try:
            with self._tool_call_span(
                call, SpanKind.REALTIME_TOOL_CALL, "realtime_tool", delegation_id=delegation_id
            ) as span:
                # The channel's RealtimeToolsMixin is the host of every door.
                host = cast("ToolCallHost", self)
                try:
                    outcome = await run_tool_call(host, call, _BackendDoor())
                except asyncio.CancelledError:
                    await self._report_cut_backend_call(call)
                    if not _take_back_ending_cut(call):
                        raise
                    outcome = cancelled_outcome(call, SESSION_ENDED)
                span.close(outcome)
        finally:
            self._close_tool_call(call)
        return outcome

    async def _report_cut_backend_call(self, call: RealtimeToolCall) -> None:
        """Report a backend call the end of its delegation cut, once, as
        cancelled (RFC §9.3). A call the session's end took off the books is
        reported there, with its own reason."""
        if not self._tool_calls.holds(call):
            return
        await shielded(
            report_cancelled_call(cast("ToolCallHost", self), call, "The delegation ended")
        )

    def _backend_call(
        self,
        session: VoiceSession,
        delegation_id: str,
        name: str,
        arguments: dict[str, Any],
        tool_call_id: str | None = None,
    ) -> RealtimeToolCall:
        """A call a backend reports outside the gate, under an id of its
        delegation, in the session's room."""
        call = RealtimeToolCall(
            session,
            _backend_call_id(delegation_id, tool_call_id),
            name,
            arguments,
            chain_depth=self._session_answer(session.id),
        )
        call.room_id = self._session_rooms.get(session.id) or session.room_id
        return call

    async def _report_backend_refusal(
        self,
        session: VoiceSession,
        delegation_id: str,
        name: str,
        arguments: dict[str, Any],
        body: str,
        *,
        cancelled: bool = False,
        refused: bool = True,
        detail: str | None = None,
    ) -> None:
        """Report a call the backend's own loop ended before the gate (its
        arguments did not read, a stop cut it), as the gate reports one, with
        its outcome: cancelled, refused, or failed, and what failed; under
        the id its model gave it."""
        call = self._backend_call(session, delegation_id, name, arguments, model_call_id())
        if cancelled:
            kind = OutcomeKind.CANCELLED
        else:
            kind = OutcomeKind.REFUSED if refused else OutcomeKind.FAILED
        outcome = ToolOutcome(kind, body, detail=detail)
        await report_failed_call(cast("ToolCallHost", self), call, outcome)

    async def _report_backend_call(
        self,
        session: VoiceSession,
        delegation_id: str,
        name: str,
        arguments: dict[str, Any],
        result: str,
        *,
        is_error: bool = False,
        detail: str | None = None,
        tool_call_id: str | None = None,
    ) -> None:
        """Report a call the backend's own provider served, outside the gate,
        as an AIChannel reports one: served or failed, once (RFC §9.3)."""
        call = self._backend_call(session, delegation_id, name, arguments, tool_call_id)
        await report_served_elsewhere(
            cast("ToolCallHost", self), call, result, is_error=is_error, detail=detail
        )


def _backend_call_id(delegation_id: str, tool_call_id: str | None) -> str:
    """The id a backend's call is reported under: its model's within the
    delegation's, or one minted for a backend that gives none."""
    return f"{delegation_id}:{tool_call_id or uuid4().hex[:8]}"


class _MissingCallerQuestionError(Exception):
    """The backend has never received the caller's request in this session."""


@dataclass
class BackendHandoverState:
    """Keep undelivered words across a refused handoff or a failed role lookup."""

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    pending: list[TranscriptLine] = field(default_factory=list)
    consumed: int = 0  # Number of transcript lines already handed to the backend.


@dataclass(frozen=True)
class _Handover:
    """What a delegation took when it was handed over."""

    state: BackendHandoverState
    through: int  # Include only lines received by the time this delegation arrived.
    room_id: str | None


class _BackendDoor:
    """A reasoning backend's call: its outcome goes back to the backend's
    model, which awaits it, never to the provider (RFC §12.4.1)."""

    channel_serves = False
    can_activate = False
    takes_images = False

    async def deliver(self, call: RealtimeToolCall, outcome: ToolOutcome) -> bool:
        return True


def _take_back_ending_cut(call: RealtimeToolCall) -> bool:
    """Take back the cancellation the current task got when it is an ending's
    cut of *call* alone: the call runs in a task of its own, under a
    delegation the ending spared (its cause is another of the delegation's
    calls). Whether it was one: the cut is then the call's cancelled outcome,
    so the delegation's turn is not cut with it (RFC §12.4)."""
    task = asyncio.current_task()
    carrier = call.carrier
    if task is None or carrier is None or task is carrier or carrier.cancelling():
        return False
    if task.cancelling() != 1:
        return False
    task.uncancel()
    return True


# The delegations one of their own calls ended: their cancellation is
# scheduled (_end_delegation_after), and no call of theirs runs before it.
_ENDED_BY_OWN_CALL: weakref.WeakSet[asyncio.Task[Any]] = weakref.WeakSet()


def _end_delegation_after(call: RealtimeToolCall) -> None:
    """End the delegation holding *call* once the call returned on the
    session its own ending closed: nothing is left to answer it, and no
    further round runs (RFC §12.4)."""
    carrier = call.carrier
    if carrier is not None and call.caused_ending:
        _ENDED_BY_OWN_CALL.add(carrier)
        asyncio.get_running_loop().call_soon(carrier.cancel)


async def _no_call_after_own_ending() -> None:
    """Cut a call its delegation makes after one that ended the delegation:
    it neither runs, nor is reported, nor returns to the backend (RFC §12.4).

    The ending's cancellation is already scheduled; without waiting for it,
    a call refused at once (its session is gone) would hand the backend a
    result before the cancellation lands.
    """
    carrier = carrying_task()
    if carrier is None or carrier not in _ENDED_BY_OWN_CALL:
        return
    if asyncio.current_task() is carrier:
        await asyncio.get_running_loop().create_future()  # the cancellation lands here
    raise asyncio.CancelledError("the delegation ended")


async def _without_mark_copies(transcript: list[TranscriptLine]) -> list[TranscriptLine]:
    """*transcript* as a backend receives it, the host's own included: a copy
    of a runtime mark in a line replaced (RFC §6.4), the patterns compiled off
    the event loop first."""
    await compile_mark_patterns()
    return [replace(line, text=without_mark_copies(line.text)) for line in transcript]
