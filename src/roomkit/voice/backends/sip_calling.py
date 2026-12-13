"""SIP inbound/outbound call handling mixin."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from roomkit.core.task_utils import _finish_cleanup, log_task_exception
from roomkit.models.trace import ProtocolTrace
from roomkit.telemetry.redaction import redact
from roomkit.voice.backends._sip_types import (
    CODEC_INFO,
    PT_PCMU,
    SIPSessionState,
    _notify_disconnected,
    is_usable_rtp_address,
    logger,
    parse_bye_reason,
    redact_sip_credentials,
    resolve_local_ip,
)
from roomkit.voice.base import VoiceSession, VoiceSessionState

__all__ = ["SIPCallingMixin"]

# How long we remember a call_id after cleanup so retransmitted /
# late carrier BYEs are recognized as cleanup-race noise rather than
# real state desync. 60 seconds covers the common case of a carrier
# session timer firing slightly after our own BYE, plus a few RTT
# retransmits for the BYE-200OK exchange.
_RECENTLY_ENDED_TTL_SECONDS = 60.0

# Soft cap on the recently-ended set to bound memory under high call
# churn. Eviction is opportunistic — when the set grows past this,
# we drop expired entries on the next cleanup. The cap is generous
# because we only carry one float per ended call_id.
_RECENTLY_ENDED_SOFT_CAP = 1024


@dataclass
class _CallSetup:
    """Resources owned by an unfinished call, until publication succeeds."""

    rtp_port: int
    incoming_call: Any = None
    outgoing_call: Any = None
    media: Any = None
    session_id: str | None = None
    answered: bool = False
    committed: bool = False


@runtime_checkable
class SIPCallingHost(Protocol):
    """Contract: capabilities a host class must provide for SIPCallingMixin.

    Attributes provided by the host's ``__init__``:
        _aiosipua: The aiosipua module (lazy-imported, no type stubs).
        _rtp_bridge: RTP bridge module for call sessions.
        _transport: The SIP UDP transport.
        _uac: The SIP User Agent Client.
        _local_rtp_ip: Local IP for RTP binding.
        _advertised_ip: IP to advertise in SDP/Contact headers.
        _supported_codecs: List of supported codec payload types.
        _dtmf_payload_type: RTP payload type for RFC 2833 DTMF.
        _server_name: SDP session name.
        _jitter_capacity: Jitter buffer capacity in packets.
        _jitter_prefetch: Jitter buffer prefetch threshold.
        _skip_audio_gaps: Whether to skip silence gaps in RTP.
        _user_agent: User-Agent header value.
        _auth_users: Username-to-password map for inbound auth.
        _session_states: Consolidated per-session state.
        _call_to_session: Maps SIP Call-ID to session ID.
        _recently_ended_call_ids: TTL set of call_ids cleaned up within the last
            ``_RECENTLY_ENDED_TTL_SECONDS``. Used to differentiate cleanup-race
            BYEs (carrier retransmits, late counter-BYEs after our own BYE) from
            real state desync.
        _pending_reinvite_calls: Re-INVITEs pending session creation.
        _reserved_session_ids: Session ids claimed by an INVITE still being set
            up, so a second INVITE naming the same caller-chosen id is refused
            rather than allowed to displace the first.
        _max_sessions: Concurrent session cap; 0 disables it.
        _available_ports: Pool of available RTP ports.
        _allocated_ports: Currently allocated RTP ports.
        _transport_addr_resolved: Whether transport address has been resolved.
        _trace_emitter: Protocol trace emitter callback.
        _on_call_callback: Callback for new calls (routing).
        _session_ready_callbacks: Callbacks when audio path is ready.
        _disconnect_callbacks: Callbacks for session disconnect.

    Cross-mixin methods (implemented elsewhere in the MRO):
        _validate_invite_auth: Check digest auth on INVITE (SIPAuthMixin).
        has_auth: Whether either auth_users or a resolver is configured (SIPAuthMixin).
        _invite_filter: Optional pre-accept filter (SIPAuthMixin).
        _make_audio_handler: Create audio callback for session (SIPAudioMixin).
        _make_dtmf_handler: Create DTMF callback for session (SIPAudioMixin).
    """

    _aiosipua: Any
    _rtp_bridge: Any
    _transport: Any
    _uac: Any
    _local_rtp_ip: str
    _advertised_ip: str | None
    _supported_codecs: list[int]
    _dtmf_payload_type: int
    _server_name: str
    _jitter_capacity: int
    _jitter_prefetch: int
    _skip_audio_gaps: bool
    _plc: bool
    _cn: bool
    _cn_payload_type: int
    _playout: bool
    _playout_max_delay_ms: int
    _duplicate_tx: bool
    _symmetric_rtp: bool
    _user_agent: str | None
    _auth_users: dict[str, str] | None
    _session_states: dict[str, SIPSessionState]
    _call_to_session: dict[str, str]
    _recently_ended_call_ids: dict[str, float]
    _pending_reinvite_calls: dict[str, Any]
    _reserved_session_ids: set[str]
    _max_sessions: int
    _available_ports: set[int]
    _allocated_ports: set[int]
    _transport_addr_resolved: bool
    _trace_emitter: Any
    _on_call_callback: Any
    _session_ready_callbacks: list[Any]
    _disconnect_callbacks: list[Any]
    _send_silence_on_answer: float
    _closing: bool
    _setup_tasks: set[asyncio.Task[Any]]

    def _validate_invite_auth(self, call: Any) -> bool: ...

    def has_auth(self) -> bool: ...

    def _make_audio_handler(self, session: VoiceSession) -> Any: ...

    def _send_pcm_bytes(
        self, session: VoiceSession, call_session: Any, pcm_data: bytes
    ) -> None: ...

    def _make_dtmf_handler(self, session: VoiceSession) -> Any: ...


class SIPCallingMixin:
    """Mixin providing inbound INVITE handling and outbound dial() for SIPVoiceBackend.

    Host contract: :class:`SIPCallingHost`.
    """

    _aiosipua: Any
    _rtp_bridge: Any
    _transport: Any
    _uac: Any
    _local_rtp_ip: str
    _advertised_ip: str | None
    _supported_codecs: list[int]
    _dtmf_payload_type: int
    _server_name: str
    _jitter_capacity: int
    _jitter_prefetch: int
    _skip_audio_gaps: bool
    _plc: bool
    _cn: bool
    _cn_payload_type: int
    _playout: bool
    _playout_max_delay_ms: int
    _duplicate_tx: bool
    _symmetric_rtp: bool
    _user_agent: str | None
    _auth_users: dict[str, str] | None
    _session_states: dict[str, SIPSessionState]
    _call_to_session: dict[str, str]
    _recently_ended_call_ids: dict[str, float]
    _pending_reinvite_calls: dict[str, Any]
    _reserved_session_ids: set[str]
    _max_sessions: int
    _available_ports: set[int]
    _allocated_ports: set[int]
    _transport_addr_resolved: bool
    _trace_emitter: Any
    _on_call_callback: Any
    _session_ready_callbacks: list[Any]
    _disconnect_callbacks: list[Any]
    _send_silence_on_answer: float
    _closing: bool
    _setup_tasks: set[asyncio.Task[Any]]
    _validate_invite_auth: Any  # see SIPCallingHost — cross-mixin, from SIPAuthMixin
    has_auth: Any  # see SIPCallingHost — cross-mixin, from SIPAuthMixin
    _invite_filter: Any  # see SIPCallingHost — cross-mixin, from SIPAuthMixin
    _make_audio_handler: Any  # see SIPCallingHost — cross-mixin, from SIPAudioMixin
    _make_dtmf_handler: Any  # see SIPCallingHost — cross-mixin, from SIPAudioMixin
    _send_pcm_bytes: Any  # see SIPCallingHost — cross-mixin, from SIPAudioMixin

    # -------------------------------------------------------------------------
    # Inbound call handling
    # -------------------------------------------------------------------------

    @contextlib.asynccontextmanager
    async def _call_setup(self, incoming_call: Any = None) -> AsyncGenerator[_CallSetup, None]:
        """Commit a call or release all of its resources, including on cancellation."""
        if self._closing:
            raise RuntimeError("SIP backend is closing")
        setup = _CallSetup(self._allocate_rtp_port(), incoming_call=incoming_call)
        task = asyncio.current_task()
        if task is not None:
            self._setup_tasks.add(task)
        try:
            yield setup
            if self._closing:
                setup.committed = False
                raise asyncio.CancelledError("SIP backend closed during call setup")
        finally:
            try:
                if not setup.committed:
                    await _finish_cleanup(self._rollback_call_setup(setup))
            finally:
                if task is not None:
                    self._setup_tasks.discard(task)

    async def _rollback_call_setup(self, setup: _CallSetup) -> None:
        if setup.media is not None:
            with contextlib.suppress(Exception):
                await setup.media.close()
        out_call = setup.outgoing_call
        if out_call is not None and self._uac is not None:
            with contextlib.suppress(Exception):
                # A 200 may have arrived just as wait_answered was cancelled.
                confirmed = getattr(getattr(out_call, "dialog", None), "state", None)
                if setup.answered or getattr(confirmed, "value", None) == "confirmed":
                    out_call.hangup(self._uac)
                else:
                    out_call.cancel(self._uac)
            with contextlib.suppress(Exception):
                self._uac.remove_call(out_call.call_id)
            self._call_to_session.pop(out_call.call_id, None)
            self._pending_reinvite_calls.pop(out_call.call_id, None)
        elif setup.answered and setup.incoming_call is not None and self._uac is not None:
            with contextlib.suppress(Exception):
                call = setup.incoming_call
                self._uac.send_bye(call.dialog, call.source_addr)
        if setup.session_id is not None:
            self._cleanup_session(setup.session_id)
        self._release_rtp_port(setup.rtp_port)

    async def _authorize_invite(self, call: Any) -> bool:
        """Challenge and filter an INVITE before any resource is committed.

        Every entry point that accepts an INVITE MUST call this before
        allocating ports or answering — a dispatch path that skips it is an
        authentication bypass, not a shortcut.

        Returns ``False`` when the call has already been challenged or
        rejected and the caller must stop processing it.
        """
        # Challenge unauthenticated callers when auth is configured —
        # either via the static ``auth_users`` dict or a resolver
        # installed by ``set_auth_resolver``. Both count.
        if self.has_auth() and not self._validate_invite_auth(call):
            return False

        # Pre-accept filter — let the application reject with a 4xx
        # before we send 200 OK. Used for application-layer routing
        # decisions (DID not provisioned, tenant not authorized, etc.)
        # that need DB access but shouldn't show up in the carrier's
        # CDR as answered-then-dropped.
        if self._invite_filter is not None:
            try:
                decision = self._invite_filter(call)
                if asyncio.iscoroutine(decision):
                    decision = await decision
            except Exception:
                logger.exception("SIP invite filter raised — rejecting with 500")
                call.reject(500, "Server Internal Error")
                return False
            if decision is not None:
                status, reason = decision
                call.reject(status, reason)
                return False

        return True

    async def _handle_invite(self, call: Any) -> None:
        """Handle an incoming SIP INVITE."""
        # Detect re-INVITE for an outbound call: the UAS only checks its
        # own _calls for existing dialogs, but outbound calls live in the
        # UAC.  If the Call-ID already maps to a session, route to the
        # re-INVITE handler instead of creating a duplicate session.
        #
        # Only for outbound calls, though. A genuine in-dialog re-INVITE on an
        # *inbound* call is routed to on_reinvite by the UAS, which validates
        # it by From/To tags and CSeq. Reaching here instead means it matched
        # no live dialog — so it is a fresh out-of-dialog INVITE that merely
        # reuses a known Call-ID, and taking this shortcut would apply its SDP
        # to the existing session without authentication. Let it fall through
        # to the normal path, where it is challenged and then refused for
        # claiming a live session id.
        if call.call_id in self._call_to_session and self._is_outbound_call(call.call_id):
            self._handle_reinvite(call)
            return

        if self._closing:
            call.reject(503, "Service Unavailable")
            return
        if not await self._authorize_invite(call):
            return

        if self._closing:
            call.reject(503, "Service Unavailable")
            return
        session_id = self._claim_session_id(call)
        if session_id is None:
            return
        try:
            await self._setup_inbound_call(call, session_id)
        finally:
            self._reserved_session_ids.discard(session_id)

    def _is_outbound_call(self, call_id: str) -> bool:
        """Whether *call_id* belongs to a call this backend placed."""
        session_id = self._call_to_session.get(call_id)
        if session_id is None:
            return False
        state = self._session_states.get(session_id)
        return state is not None and state.outgoing_call is not None

    def _claim_session_id(self, call: Any) -> str | None:
        """Reserve the session id this INVITE asks for, or reject the call.

        The id is ``X-Session-ID`` when the caller sent one, so the caller
        picks it. Everything downstream keys on it alone — ``send_audio``,
        ``send_dtmf``, ``disconnect``, and the voice channel's own room
        binding — so letting a second INVITE take a live id hands whoever
        sent it the first call's audio path in both directions, while the
        displaced session's RTP port, socket and RTCP task leak because
        cleanup can no longer reach them.

        A collision is therefore refused, not reconciled: a legitimate PBX
        never reuses a live id, and we cannot tell a confused one from a
        hostile one. The reservation is held across the awaits below so two
        INVITEs racing on the same id cannot both pass this check.
        """
        # Answer honestly when full rather than allocating into an empty pool
        # and failing somewhere further in. Without this the caller gets no
        # final response at all and waits out its own timer.
        if self._max_sessions > 0:
            live = len(self._session_states) + len(self._reserved_session_ids)
            if live >= self._max_sessions:
                logger.warning(
                    "Rejecting INVITE: at capacity (%d sessions, max_sessions=%d, call_id=%s)",
                    live,
                    self._max_sessions,
                    call.call_id,
                )
                call.reject(503, "Service Unavailable")
                return None

        session_id = call.session_id or call.call_id
        if session_id in self._session_states or session_id in self._reserved_session_ids:
            logger.warning(
                "Rejecting INVITE: session id %s is already in use (call_id=%s)",
                session_id,
                call.call_id,
            )
            logger.debug("The rejected INVITE %s came from %s", call.call_id, redact(call.caller))
            call.reject(486, "Busy Here")
            return None
        self._reserved_session_ids.add(session_id)
        return session_id

    async def _setup_inbound_call(self, call: Any, session_id: str) -> None:
        """Negotiate media, answer the INVITE, and register the session."""
        if call.sdp_offer is None:
            call.reject(488, "Not Acceptable Here")
            return

        async with self._call_setup(call) as setup:
            rtp_port = setup.rtp_port
            setup.session_id = session_id
            bind_ip = self._resolve_local_ip(call.source_addr)
            sdp_ip = self._advertised_ip or bind_ip

            # Resolve transport address once so SIP Contact headers use a
            # routable IP instead of 0.0.0.0.  Without this, the remote
            # party (PBX) cannot route BYE back to us and sessions linger.
            if (
                not self._transport_addr_resolved
                and self._transport is not None
                and self._transport.local_addr[0] in ("0.0.0.0", "")  # nosec B104
            ):
                self._transport.local_addr = (sdp_ip, self._transport.local_addr[1])
                self._transport_addr_resolved = True

            try:
                call_session = self._rtp_bridge.CallSession(
                    local_ip=bind_ip,
                    rtp_port=rtp_port,
                    offer=call.sdp_offer,
                    advertised_ip=self._advertised_ip,
                    supported_codecs=self._supported_codecs,
                    dtmf_payload_type=self._dtmf_payload_type,
                    session_name=self._server_name,
                    jitter_capacity=self._jitter_capacity,
                    jitter_prefetch=self._jitter_prefetch,
                    skip_audio_gaps=self._skip_audio_gaps,
                    plc=self._plc,
                    cn=self._cn,
                    cn_payload_type=self._cn_payload_type,
                    playout=self._playout,
                    playout_max_delay_ms=self._playout_max_delay_ms,
                    duplicate_tx=self._duplicate_tx,
                    symmetric_rtp=self._symmetric_rtp,
                )
            except Exception:
                logger.exception("SDP negotiation failed for call %s", call.call_id)
                call.reject(488, "Not Acceptable Here")
                return

            setup.media = call_session
            call.ringing()
            call.accept(call_session.sdp_answer)
            setup.answered = True
            try:
                await call_session.start()
            except Exception:
                logger.exception(
                    "RTP session start failed for call %s — tearing down",
                    call.call_id,
                )
                return

            if self._closing:
                raise asyncio.CancelledError("SIP backend closed during RTP startup")

            # Store per-session codec info for sample rate awareness
            codec_rate = call_session.codec_sample_rate  # 16000 for G.722, 8000 for G.711
            clock_rate = call_session.clock_rate  # 8000 for both (G.722 RFC 3551 quirk)

            # Extract routing metadata from X-headers
            room_id = call.room_id or call.call_id
            participant_id = call.session_id or call.caller

            # Extract display name and user from SIP From header
            from_addr = call.invite.from_addr
            caller_display_name = from_addr.display_name if from_addr else None
            caller_user = from_addr.uri.user if from_addr else None

            session = VoiceSession(
                id=session_id,
                room_id=room_id,
                participant_id=participant_id,
                channel_id="voice",
                state=VoiceSessionState.ACTIVE,
                metadata={
                    "backend": "sip",
                    "call_id": call.call_id,
                    "caller": call.caller,
                    "callee": call.callee,
                    "caller_display_name": caller_display_name,
                    "caller_user": caller_user,
                    "room_id": room_id,
                    "x_headers": call.x_headers,
                    "input_sample_rate": codec_rate,
                    "output_sample_rate": codec_rate,
                    "codec_sample_rate": codec_rate,
                },
            )

            # Store consolidated session state
            state = SIPSessionState(
                session=session,
                call_session=call_session,
                incoming_call=call,
                codec_rate=codec_rate,
                clock_rate=clock_rate,
                rtp_port=rtp_port,
            )
            self._session_states[session.id] = state
            self._call_to_session[call.call_id] = session.id

            # Wire audio callback (after state is stored so handlers can access it)
            call_session.on_audio = self._make_audio_handler(session)
            call_session.on_dtmf = self._make_dtmf_handler(session)

            # Apply any re-INVITE that arrived before session state was ready
            _pending_call = (
                self._pending_reinvite_calls.pop(session.id, None) or state.pending_reinvite_call
            )
            state.pending_reinvite_call = None
            if _pending_call is not None:
                _pending_call.accept(call_session.sdp_answer)
                _pending_sdp = getattr(_pending_call, "sdp_offer", None)
                if _pending_sdp is None:
                    _pending_sdp = state.pending_reinvite_sdp
                if _pending_sdp is not None:
                    rtp_addr = _pending_sdp.rtp_address
                    if rtp_addr is not None and rtp_addr != call_session.remote_addr:
                        if is_usable_rtp_address(rtp_addr):
                            call_session.update_remote(rtp_addr)
                        else:
                            # A re-INVITE parked before the session existed still
                            # gets its address checked — this path applies it at
                            # the moment media starts, so an unchecked one would
                            # redirect the call from its first packet.
                            logger.warning(
                                "Queued re-INVITE proposed unusable RTP target %s "
                                "(session=%s) — ignored",
                                rtp_addr,
                                session.id,
                            )
                state.pending_reinvite_sdp = None

            logger.info(
                "SIP call accepted: session=%s, room=%s, call_id=%s",
                session.id,
                room_id,
                call.call_id,
            )

            # Emit protocol traces for the INVITE + 200 OK
            if self._trace_emitter is not None:
                invite_raw = redact_sip_credentials(
                    call.invite.serialize() if hasattr(call, "invite") else None
                )
                self._trace_emitter(
                    ProtocolTrace(
                        channel_id=session.channel_id,
                        direction="inbound",
                        protocol="sip",
                        summary=f"INVITE from {call.caller} to {call.callee}",
                        raw=invite_raw,
                        metadata={
                            "call_id": call.call_id,
                            "caller": call.caller,
                            "callee": call.callee,
                            "x_headers": call.x_headers,
                        },
                        session_id=session.id,
                        room_id=room_id,
                    )
                )
                self._trace_emitter(
                    ProtocolTrace(
                        channel_id=session.channel_id,
                        direction="outbound",
                        protocol="sip",
                        summary=f"200 OK (codec={codec_rate}Hz, rtp_clock={clock_rate}Hz)",
                        raw=call_session.sdp_answer
                        if hasattr(call_session, "sdp_answer")
                        else None,
                        metadata={
                            "call_id": call.call_id,
                            "codec_sample_rate": codec_rate,
                            "clock_rate": clock_rate,
                            "rtp_port": rtp_port,
                        },
                        session_id=session.id,
                        room_id=room_id,
                    )
                )

            # Fire on_call callback so the app can route to a room
            if self._on_call_callback is not None:
                self._on_call_callback(session)

            # Audio path is live — fire session ready callbacks
            for cb in self._session_ready_callbacks:
                cb(session)
            setup.committed = True

    def _handle_reinvite(self, call: Any) -> None:
        """Handle a re-INVITE (session timer refresh or media update)."""
        session_id = self._call_to_session.get(call.call_id)
        if session_id is None:
            logger.warning("re-INVITE for unknown call_id: %s", call.call_id)
            return

        state = self._session_states.get(session_id)
        if state is None or state.call_session is None:
            if state is not None:
                state.pending_reinvite_call = call
                if call.sdp_offer is not None:
                    state.pending_reinvite_sdp = call.sdp_offer
            else:
                self._pending_reinvite_calls[session_id] = call
            logger.info("re-INVITE queued for session %s (CallSession pending)", session_id)
            return

        call_session = state.call_session
        call.accept(call_session.sdp_answer)

        if call.sdp_offer is not None:
            rtp_addr = call.sdp_offer.rtp_address
            if rtp_addr is not None and rtp_addr != call_session.remote_addr:
                if not is_usable_rtp_address(rtp_addr):
                    # Hold (0.0.0.0 / port 0) and unroutable targets are not
                    # destinations. Keep sending where we were rather than
                    # letting the offer redirect the stream.
                    logger.warning(
                        "re-INVITE proposed unusable RTP target %s (session=%s) — ignored",
                        rtp_addr,
                        session_id,
                    )
                else:
                    logger.info(
                        "re-INVITE updated RTP target: %s → %s (session=%s)",
                        call_session.remote_addr,
                        rtp_addr,
                        session_id,
                    )
                    call_session.update_remote(rtp_addr)

        logger.info("re-INVITE accepted for session %s", session_id)

        if self._trace_emitter is not None:
            session = state.session
            if session is not None:
                self._trace_emitter(
                    ProtocolTrace(
                        channel_id=session.channel_id,
                        direction="inbound",
                        protocol="sip",
                        summary=f"re-INVITE from {call.caller} (session refresh)",
                        raw=None,
                        metadata={"call_id": call.call_id},
                        session_id=session.id,
                        room_id=session.metadata.get("room_id"),
                    )
                )

    def _handle_bye(self, call: Any, request: Any) -> None:
        """Handle a remote BYE (call hangup)."""
        session_id = self._call_to_session.get(call.call_id)
        if session_id is None:
            # Two cases here look identical at this layer but mean very
            # different things to an operator:
            #   1. A BYE arriving for a call we already finalized — most
            #      often a carrier retransmit because our 200 OK to its
            #      BYE got delayed, or a stray BYE from the other side
            #      after we hung up first. Cosmetic noise.
            #   2. A BYE for a call_id we never saw — points to a real
            #      state desync (dropped INVITE, dialog corruption,
            #      hostile probe).
            # Distinguish via the recently-ended TTL set so logs reflect
            # signal vs noise.
            now = time.monotonic()
            ended_at = self._recently_ended_call_ids.pop(call.call_id, None)
            if ended_at is not None and ended_at > now:
                logger.debug("BYE for recently-ended call_id: %s (cleanup race)", call.call_id)
            else:
                logger.warning("BYE for unknown call_id: %s", call.call_id)
            return

        state = self._session_states.get(session_id)
        session = state.session if state is not None else None
        call_session = state.call_session if state is not None else None

        # Parse the RFC 3326 ``Reason`` header once and stash it on the
        # session so downstream consumers (dialer, telemetry) can surface
        # the carrier-reported Q.850 cause without re-parsing the wire.
        # We also attach it to the ProtocolTrace metadata so callers that
        # only watch traces get the same signal.
        bye_raw = redact_sip_credentials(
            request.serialize() if hasattr(request, "serialize") else None
        )
        bye_reason = parse_bye_reason(bye_raw)
        if bye_reason is not None and session is not None:
            session.metadata["bye_reason"] = bye_reason

        if self._trace_emitter is not None and session is not None:
            trace_metadata: dict[str, Any] = {"call_id": call.call_id}
            if bye_reason is not None:
                trace_metadata["bye_reason"] = bye_reason
            self._trace_emitter(
                ProtocolTrace(
                    channel_id=session.channel_id,
                    direction="inbound",
                    protocol="sip",
                    summary=f"BYE from {call.caller}",
                    raw=bye_raw,
                    metadata=trace_metadata,
                    session_id=session.id,
                    room_id=session.metadata.get("room_id"),
                )
            )

        # Close RTP session, release the port, then fire disconnect callbacks.
        # Wrapped in a task because _handle_bye is called synchronously by UAS.
        task = asyncio.get_running_loop().create_task(
            self._finalize_bye(session_id, call_session, session),
            name=f"sip_bye:{session_id}",
        )
        task.add_done_callback(self._log_task_exception)

    def _handle_ack_timeout(self, call: Any) -> None:
        """Release a call whose 2xx was never ACKed (RFC 3261 §13.3.1.4).

        aiosipua gives up on the ACK after 64×T1 and has already dropped its
        own state by the time this runs; without it, ours would survive the
        call forever. That is the cheapest way to leak a session — answer the
        INVITE, never acknowledge, never send RTP — because the dialog looks
        established to us and the RTP watchdog has no packet to measure
        against.

        ``rtp_establishment_timeout`` reaps the same session eventually, but
        a minute later and by inference. This is the signal itself.
        """
        session_id = self._call_to_session.get(call.call_id)
        if session_id is None:
            logger.debug("ACK timeout for unknown call_id: %s", call.call_id)
            return

        state = self._session_states.get(session_id)
        session = state.session if state is not None else None
        call_session = state.call_session if state is not None else None

        logger.warning(
            "No ACK for 2xx on call_id=%s — releasing session %s", call.call_id, session_id
        )

        # Same teardown as a remote BYE: close RTP, release the port, tell the
        # application. Wrapped in a task because this is called synchronously
        # from the UAS.
        task = asyncio.get_running_loop().create_task(
            self._finalize_bye(session_id, call_session, session),
            name=f"sip_ack_timeout:{session_id}",
        )
        task.add_done_callback(self._log_task_exception)

    async def _finalize_bye(
        self, session_id: str, call_session: Any, session: VoiceSession | None
    ) -> None:
        """Await call_session close, then clean up state and fire callbacks."""
        if call_session is not None:
            # Snapshot RTP-sourced counters before close() drops the session —
            # afterwards CallSession.stats returns {} and the final stats log
            # would fall back to the last periodic sync (up to 5 s stale).
            state = self._session_states.get(session_id)
            if state is not None:
                state.audio_stats.sync_from_rtp(call_session.stats)
            with contextlib.suppress(Exception):
                await call_session.close()

        self._cleanup_session(session_id)

        if session is not None:
            logger.info("SIP call ended (remote BYE): session=%s", session_id)
            _notify_disconnected(session, self._disconnect_callbacks)

    # -------------------------------------------------------------------------
    # Outbound calling
    # -------------------------------------------------------------------------

    async def dial(
        self,
        to_uri: str,
        from_uri: str,
        proxy_addr: tuple[str, int],
        *,
        room_id: str | None = None,
        channel_id: str = "voice",
        codec: int = PT_PCMU,
        auth: Any | None = None,
        extra_headers: dict[str, str] | None = None,
        timeout: float = 30.0,
    ) -> VoiceSession:
        """Initiate an outbound SIP call.

        Builds an SDP offer, sends INVITE via the UAC, waits for the
        remote party to answer (200 OK), then sets up an RTP session and
        returns a :class:`VoiceSession`.

        Args:
            to_uri: SIP URI of the callee (e.g. ``"sip:alice@example.com"``).
            from_uri: SIP URI of the caller (e.g. ``"sip:bot@example.com"``).
            proxy_addr: ``(host, port)`` of the outbound SIP proxy.
            room_id: Room ID for the session (defaults to the call ID).
            channel_id: Channel ID for the session.
            codec: RTP payload type number (default :data:`PT_PCMU`).
            auth: Optional :class:`~aiosipua.SipDigestAuth` for 401/407 retry.
            extra_headers: Extra SIP headers to include in the INVITE.
            timeout: Seconds to wait for the call to be answered.

        Returns:
            An active :class:`VoiceSession` for the established call.

        Raises:
            RuntimeError: If the call is rejected or the backend is not started.
            TimeoutError: If the call is not answered within *timeout* seconds.
        """
        if self._uac is None or self._transport is None:
            raise RuntimeError("SIPVoiceBackend.start() must be called before dial()")

        codec_info = CODEC_INFO.get(codec)
        if codec_info is None:
            raise ValueError(f"Unsupported codec payload type: {codec}")
        codec_name, clock_rate, codec_rate = codec_info

        async with self._call_setup() as setup:
            rtp_port = setup.rtp_port
            bind_ip = self._resolve_local_ip(proxy_addr)
            sdp_ip = self._advertised_ip or bind_ip

            if not self._transport_addr_resolved and self._transport.local_addr[0] in (
                "0.0.0.0",
                "",
            ):  # nosec B104
                self._transport.local_addr = (sdp_ip, self._transport.local_addr[1])
                self._transport_addr_resolved = True

            from aiosipua import build_sdp

            sdp_offer = build_sdp(
                local_ip=bind_ip,
                rtp_port=rtp_port,
                payload_type=codec,
                codec_name=codec_name,
                sample_rate=clock_rate,
                dtmf_payload_type=self._dtmf_payload_type,
                advertised_ip=self._advertised_ip,
            )

            out_call = self._uac.send_invite(
                from_uri=from_uri,
                to_uri=to_uri,
                remote_addr=proxy_addr,
                sdp_offer=sdp_offer,
                extra_headers=extra_headers,
                auth=auth,
            )

            setup.outgoing_call = out_call
            if self._trace_emitter is not None:
                self._trace_emitter(
                    ProtocolTrace(
                        channel_id=channel_id,
                        direction="outbound",
                        protocol="sip",
                        summary=f"INVITE from {from_uri} to {to_uri}",
                        raw=None,
                        metadata={
                            "call_id": out_call.call_id,
                            "from_uri": from_uri,
                            "to_uri": to_uri,
                        },
                        session_id=None,
                        room_id=room_id,
                    )
                )

            await out_call.wait_answered(timeout=timeout)
            sip_answered_at = time.monotonic()
            setup.answered = True

            # Map call_id early so re-INVITEs arriving during RTP setup are
            # routed to _handle_reinvite instead of creating a duplicate session.
            # Overwritten with the canonical session_id after session creation.
            self._call_to_session[out_call.call_id] = out_call.call_id

            call_session = self._rtp_bridge.CallSession(
                local_ip=bind_ip,
                rtp_port=rtp_port,
                offer=out_call.sdp_answer,
                advertised_ip=self._advertised_ip,
                supported_codecs=[codec],
                dtmf_payload_type=self._dtmf_payload_type,
                session_name=self._server_name,
                jitter_capacity=self._jitter_capacity,
                jitter_prefetch=self._jitter_prefetch,
                skip_audio_gaps=self._skip_audio_gaps,
                plc=self._plc,
                cn=self._cn,
                cn_payload_type=self._cn_payload_type,
                playout=self._playout,
                playout_max_delay_ms=self._playout_max_delay_ms,
                duplicate_tx=self._duplicate_tx,
                symmetric_rtp=self._symmetric_rtp,
            )
            setup.media = call_session
            await call_session.start()

            if self._closing:
                raise asyncio.CancelledError("SIP backend closed during RTP startup")

            actual_codec_rate = call_session.codec_sample_rate
            actual_clock_rate = call_session.clock_rate

            session_id = out_call.call_id
            setup.session_id = session_id
            effective_room_id = room_id or session_id
            session = VoiceSession(
                id=session_id,
                room_id=effective_room_id,
                participant_id=to_uri,
                channel_id=channel_id,
                state=VoiceSessionState.ACTIVE,
                metadata={
                    "backend": "sip",
                    "call_id": out_call.call_id,
                    "caller": from_uri,
                    "callee": to_uri,
                    "room_id": effective_room_id,
                    "direction": "outbound",
                    "sip_answered_at": sip_answered_at,
                    "input_sample_rate": actual_codec_rate,
                    "output_sample_rate": actual_codec_rate,
                    "codec_sample_rate": actual_codec_rate,
                },
            )

            state = SIPSessionState(
                session=session,
                call_session=call_session,
                outgoing_call=out_call,
                codec_rate=actual_codec_rate,
                clock_rate=actual_clock_rate,
                rtp_port=rtp_port,
            )
            self._session_states[session.id] = state
            self._call_to_session[out_call.call_id] = session.id

            call_session.on_audio = self._make_audio_handler(session)
            call_session.on_dtmf = self._make_dtmf_handler(session)

            # Apply any re-INVITE that arrived during RTP setup
            pending_call = (
                self._pending_reinvite_calls.pop(session.id, None) or state.pending_reinvite_call
            )
            state.pending_reinvite_call = None
            if pending_call is not None:
                pending_call.accept(call_session.sdp_answer)

            pending_sdp = state.pending_reinvite_sdp
            state.pending_reinvite_sdp = None
            if pending_sdp is None and pending_call is not None:
                pending_sdp = getattr(pending_call, "sdp_offer", None)
            if pending_sdp is not None:
                rtp_addr = pending_sdp.rtp_address
                if rtp_addr is not None and rtp_addr != call_session.remote_addr:
                    if is_usable_rtp_address(rtp_addr):
                        logger.info(
                            "Applying queued re-INVITE RTP target: %s → %s (session=%s)",
                            call_session.remote_addr,
                            rtp_addr,
                            session.id,
                        )
                        call_session.update_remote(rtp_addr)
                    else:
                        logger.warning(
                            "Queued re-INVITE proposed unusable RTP target %s "
                            "(session=%s) — ignored",
                            rtp_addr,
                            session.id,
                        )

            logger.info(
                "SIP outbound call established: session=%s, call_id=%s, "
                "local_rtp=%s:%d, remote_rtp=%s:%d, codec=%s(%dHz), clock=%dHz",
                session.id,
                out_call.call_id,
                bind_ip,
                rtp_port,
                call_session.remote_addr[0],
                call_session.remote_addr[1],
                codec_name,
                actual_codec_rate,
                actual_clock_rate,
            )
            logger.debug("SIP outbound call %s went to %s", out_call.call_id, redact(to_uri))

            if self._trace_emitter is not None:
                self._trace_emitter(
                    ProtocolTrace(
                        channel_id=channel_id,
                        direction="inbound",
                        protocol="sip",
                        summary=f"200 OK (codec={actual_codec_rate}Hz, "
                        f"rtp_clock={actual_clock_rate}Hz)",
                        raw=None,
                        metadata={
                            "call_id": out_call.call_id,
                            "codec_sample_rate": actual_codec_rate,
                            "clock_rate": actual_clock_rate,
                            "rtp_port": rtp_port,
                        },
                        session_id=session.id,
                        room_id=effective_room_id,
                    )
                )

            if self._send_silence_on_answer > 0:
                n_samples = int(actual_codec_rate * self._send_silence_on_answer)
                silence_pcm = b"\x00\x00" * n_samples
                self._send_pcm_bytes(session, call_session, silence_pcm)
                logger.info(
                    "Primed outbound RTP with %.0fms of silence (session=%s) to unblock "
                    "PSTN symmetric-RTP learning",
                    self._send_silence_on_answer * 1000,
                    session.id[:8],
                )

            if self._on_call_callback is not None:
                self._on_call_callback(session)

            for cb in self._session_ready_callbacks:
                cb(session)

            setup.committed = True
            return session

    # -------------------------------------------------------------------------
    # Session cleanup & port management
    # -------------------------------------------------------------------------

    def _cleanup_session(self, session_id: str) -> None:
        """Remove all tracking state for a session."""
        state = self._session_states.pop(session_id, None)
        if state is None:
            return

        if state.transfer_result is not None and not state.transfer_result.done():
            state.transfer_result.set_result(None)
        if state.rtp_port is not None:
            self._release_rtp_port(state.rtp_port)

        # A re-INVITE parked for a session that never materialised would
        # otherwise sit here forever — one entry per INVITE, unbounded.
        self._pending_reinvite_calls.pop(session_id, None)

        # Record the call_ids in the recently-ended TTL set so the next
        # late carrier BYE for them logs at DEBUG instead of WARNING.
        # Eviction is opportunistic — we only purge when the set grows
        # past the soft cap, which keeps the cost per cleanup at O(1)
        # for the common case.
        now = time.monotonic()
        expiry = now + _RECENTLY_ENDED_TTL_SECONDS
        if state.incoming_call is not None:
            cid = state.incoming_call.call_id
            self._call_to_session.pop(cid, None)
            self._recently_ended_call_ids[cid] = expiry
        if state.outgoing_call is not None:
            cid = state.outgoing_call.call_id
            self._call_to_session.pop(cid, None)
            self._recently_ended_call_ids[cid] = expiry
        if len(self._recently_ended_call_ids) > _RECENTLY_ENDED_SOFT_CAP:
            self._recently_ended_call_ids = {
                k: v for k, v in self._recently_ended_call_ids.items() if v > now
            }

        stats = state.audio_stats
        if state.call_session is not None:
            # Best-effort refresh; falls back to the value snapshotted at
            # close time when the RTP session is already gone.
            stats.sync_from_rtp(state.call_session.stats)
        inbound_info = ""
        if stats.inbound_rtp_lost is not None:
            inbound_info += f" rtp_lost={stats.inbound_rtp_lost}"
        if stats.inbound_late_dropped is not None:
            inbound_info += f" late_dropped={stats.inbound_late_dropped}"
        rr_info = "none"
        if stats.has_remote_report:
            rr_jitter_ms = stats.remote_jitter_units * 1000.0 / state.clock_rate
            rr_info = (
                f"lost={stats.remote_packets_lost}"
                f" loss={stats.remote_fraction_lost / 2.56:.1f}%"
                f" jitter={rr_jitter_ms:.0f}ms"
            )
        logger.info(
            "SIP session %s final stats: IN pkts=%d bytes=%d gaps=%d"
            " max_gap=%.0fms concealed=%d%s | OUT frames=%d bytes=%d | RR %s",
            session_id[:8],
            stats.inbound_packets,
            stats.inbound_bytes,
            stats.inbound_gaps,
            stats.inbound_max_gap_ms,
            stats.concealed_frames,
            inbound_info,
            stats.outbound_frames,
            stats.outbound_bytes,
            rr_info,
        )
        if state.send_frame_count:
            logger.info(
                "SIP session %s: sent %d RTP frames total",
                session_id,
                state.send_frame_count,
            )

        if state.playback_task is not None:
            state.playback_task.cancel()
        if state.pacer is not None:
            state.pacer.interrupt()
            with contextlib.suppress(RuntimeError):
                t = asyncio.get_running_loop().create_task(
                    state.pacer.stop(),
                    name=f"pacer_stop:{session_id}",
                )
                t.add_done_callback(log_task_exception)

        state.session.state = VoiceSessionState.ENDED

    def _allocate_rtp_port(self) -> int:
        """Allocate an even RTP port from the available pool."""
        if not self._available_ports:
            raise RuntimeError(
                f"No RTP ports available (all {len(self._allocated_ports)} ports in use)"
            )
        port = self._available_ports.pop()
        self._allocated_ports.add(port)
        return port

    def _release_rtp_port(self, port: int) -> None:
        """Return an RTP port to the available pool."""
        self._allocated_ports.discard(port)
        self._available_ports.add(port)

    def _resolve_local_ip(self, remote_addr: tuple[str, int]) -> str:
        """Return the local IP to advertise in SDP."""
        return resolve_local_ip(self._local_rtp_ip, remote_addr)

    # Use shared log_task_exception from roomkit.core.task_utils
    _log_task_exception = staticmethod(log_task_exception)
