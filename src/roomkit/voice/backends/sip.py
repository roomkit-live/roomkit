"""SIP voice backend using aiosipua + aiortp.

This backend listens for incoming SIP calls (INVITE), negotiates codecs
via SDP, creates RTP sessions for audio streaming, and handles the full
call lifecycle (BYE, CANCEL).  Calls are routed to roomkit rooms using
X-headers (X-Room-ID, X-Session-ID) set by the PBX/proxy.

Requires the ``aiosipua[rtp]`` optional dependency::

    pip install roomkit[sip]

Usage::

    from roomkit.voice.backends import SIPVoiceBackend

    backend = SIPVoiceBackend(
        local_sip_addr=("0.0.0.0", 5060),
        local_rtp_ip="10.0.0.5",
        rtp_port_start=10000,
    )
    @backend.on_call
    async def handle_call(session):
        await kit.process_inbound(parse_voice_session(session, channel_id="voice"))

    await backend.start()
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable
from typing import Any

from roomkit.core.callbacks import subscribe_callback
from roomkit.core.task_utils import cancel_and_wait, log_task_exception
from roomkit.voice.backends._sip_types import (
    PT_G722,
    PT_PCMA,
    PT_PCMU,
    CallCallback,
    DTMFReceivedCallback,
    SIPSessionState,
    import_aiosipua,
    import_rtp_bridge,
    logger,
    wrap_async,
)
from roomkit.voice.backends.base import (
    AudioPlayedCallback,
    AudioReceivedCallback,
    SessionReadyCallback,
    TransportDisconnectCallback,
    VoiceBackend,
)
from roomkit.voice.backends.sip_audio import SIPAudioMixin
from roomkit.voice.backends.sip_auth import SIPAuthMixin
from roomkit.voice.backends.sip_calling import SIPCallingMixin
from roomkit.voice.base import (
    BargeInCallback,
    VoiceCapability,
    VoiceSession,
)

__all__ = [
    "PT_G722",
    "PT_PCMA",
    "PT_PCMU",
    "SIPVoiceBackend",
]


class SIPVoiceBackend(SIPAuthMixin, SIPCallingMixin, SIPAudioMixin, VoiceBackend):
    """VoiceBackend that handles incoming SIP calls with full lifecycle.

    Listens for SIP INVITE requests, negotiates codecs via SDP, creates
    RTP sessions for audio streaming, and handles BYE/CANCEL for call
    teardown.  Incoming calls are auto-accepted; an ``on_call`` callback
    lets the application route the session to a room.

    Args:
        local_sip_addr: ``(host, port)`` to bind the SIP listener.
        local_rtp_ip: IP address for RTP media binding.
        advertised_ip: Public IP to advertise in SDP ``c=``/``o=`` lines
            and SIP Contact/Via headers when behind NAT.  RTP sockets
            still bind to *local_rtp_ip*.  Default ``None`` (use the
            resolved local IP for everything).
        rtp_port_start: First RTP port to allocate.
        rtp_port_end: Last RTP port in the allocation range.
        supported_codecs: List of payload type numbers to accept
            (default ``[PT_G722, PT_PCMU, PT_PCMA]``).
        dtmf_payload_type: RTP payload type for RFC 4733 DTMF events.
        user_agent: Value for the SIP ``User-Agent`` header in responses.
        server_name: SDP session name (``s=`` line) in answers.
        jitter_capacity: Maximum number of packets the RTP jitter buffer
            can hold.  Default 32 (~640 ms at 20 ms/packet).
        jitter_prefetch: Number of packets to accumulate before starting
            playout.  Default 0 (start immediately, optimised for low
            latency).
        skip_audio_gaps: When ``True`` (default), gaps in the RTP stream
            are skipped rather than stalling the jitter buffer.
        plc: When ``True`` (default), packets confirmed lost are replaced
            with concealment PCM (native Opus PLC, or last-frame repetition
            fading to silence), keeping the inbound stream temporally
            continuous for the pipeline (recorder duration, AEC alignment).
            Effective only with ``skip_audio_gaps``.  The per-session
            ``concealed_frames`` counter is exposed in the audio stats.
        cn: When ``True``, outbound silence carries RFC 3389 comfort noise
            instead of dead air (via aiortp).  Default ``False``.
        cn_payload_type: RTP payload type for comfort noise (default 13,
            the static CN assignment).
        playout: When ``True``, inbound audio is delivered on a steady
            clock through aiortp's adaptive playout buffer — depth tracks
            the measured network jitter (EWMA), with deadline-based
            concealment.  The inbound defense for jittery links (WiFi
            callers, congested paths).  ``jitter_prefetch`` only applies
            when this is off.  Default ``False``.
        playout_max_delay_ms: Upper bound on the adaptive buffer depth —
            the most latency playout may add to absorb jitter (default 200).
        duplicate_tx: When ``True``, every outbound RTP datagram is sent
            twice — the duplicate rides the next frame's send, ~20 ms
            later (via aiortp).  Receivers dedupe by sequence number, so
            no negotiation is needed; bandwidth doubles.  The outbound
            defense for lossy links.  Default ``False``.
        symmetric_rtp: When ``True``, follow the remote RTP address from the
            packets that actually arrive (RFC 4961 latching, via aiortp)
            instead of trusting the address in the SDP for the whole call.
            Requires ``aiosipua>=0.7.1``.

            Two things it buys.  It is the ordinary fix for a caller behind
            NAT, whose advertised address is not the one its packets come
            from.  And it limits media redirection: an offer pointing at a
            third party stops being followed the moment the caller sends
            anything of its own.

            What it does **not** do is stop a caller that stays silent.
            Latching only fires on an inbound packet, so an INVITE that
            advertises someone else's address and then sends nothing keeps
            the stream aimed there.  ``rtp_establishment_timeout`` is what
            bounds that one, and authentication is what prevents it.

            Default ``False``, matching aiortp and aiosipua, so enabling it
            is a deliberate change to how media is addressed mid-call.
        rtp_inactivity_timeout: Seconds of RTP silence before forcing
            session disconnect (safety net for missed BYE).  Set to 0
            to disable.  Default 30.
        rtp_establishment_timeout: Seconds an answered session may hold its
            RTP port without ever receiving a packet.  ``rtp_inactivity_timeout``
            cannot cover this — it measures time since the last packet, and
            there has been none — so a caller that takes the 200 OK and then
            stays silent would hold a port, a socket and an RTCP task for the
            life of the process.  Set to 0 to disable.  Default 60.
        max_sessions: Maximum concurrent sessions.  Further INVITEs are
            answered ``503 Service Unavailable`` with a ``Retry-After``
            rather than allowed to drain the RTP port pool.  Set to 0 for
            no limit.  Default 0 — deployments behind a trusted PBX are
            already bounded by it; set this whenever the port is reachable
            more widely.
        auth_users: Optional mapping of ``username → password`` for
            inbound digest authentication.  When set, incoming INVITEs
            without valid credentials are challenged with 401.  For
            multi-tenant or large credential stores prefer
            :meth:`set_auth_resolver` instead — the resolver is consulted
            on every authentication attempt, so the application owns
            credential storage.

            **Authentication is off unless one of the two is configured.**
            With neither, every INVITE that reaches the port is accepted,
            and the caller also chooses its own room and session via
            ``X-Room-ID`` / ``X-Session-ID``.  That is the intended shape
            behind a trusted PBX, which sets those headers itself; it is a
            hole anywhere else.  See the Security Hardening guide.
        auth_realm: Realm string used in the ``WWW-Authenticate``
            challenge header (default ``"roomkit"``).
        send_silence_on_answer: Seconds of PCM silence to push through
            the outbound RTP pacer immediately after an outbound call is
            answered.  Used to unblock PSTN trunks whose RTP receivers
            wait for a packet from the caller before forwarding carrier
            audio ("symmetric RTP learning" / NAT latching).  Default
            ``0.0`` (disabled).  Typical value when needed: ``0.5``.
        outbound_silence_fill: When ``True``, the outbound audio pacer
            emits a 20 ms PCM silence frame whenever its queue runs dry,
            instead of stalling the RTP stream.  Keeps RTP flowing at a
            steady 50 pps so PSTN endpoints (which lack packet loss
            concealment) don't perceive glitches at sentence boundaries.
            Default ``False`` (pacer pauses during idle gaps).
        pacer_prebuffer_ms: Milliseconds of audio the outbound pacer
            accumulates before its first send.  Default ``80``.
        pacer_jitter_headroom_ms: Milliseconds of lead the outbound pacer
            keeps over wall-clock so the remote jitter buffer always has a
            safety margin.  Larger values absorb longer host-side stalls at
            the cost of barge-in latency.  Default ``60``.
    """

    def __init__(
        self,
        *,
        local_sip_addr: tuple[str, int] = ("0.0.0.0", 5060),  # nosec B104
        local_rtp_ip: str = "0.0.0.0",  # nosec B104
        advertised_ip: str | None = None,
        rtp_port_start: int = 10000,
        rtp_port_end: int = 20000,
        supported_codecs: list[int] | None = None,
        dtmf_payload_type: int = 101,
        user_agent: str | None = None,
        server_name: str = "-",
        jitter_capacity: int = 32,
        jitter_prefetch: int = 0,
        skip_audio_gaps: bool = True,
        plc: bool = True,
        cn: bool = False,
        cn_payload_type: int = 13,
        playout: bool = False,
        playout_max_delay_ms: int = 200,
        duplicate_tx: bool = False,
        symmetric_rtp: bool = False,
        rtp_inactivity_timeout: float = 30.0,
        rtp_establishment_timeout: float = 60.0,
        max_sessions: int = 0,
        auth_users: dict[str, str] | None = None,
        auth_realm: str = "roomkit",
        send_silence_on_answer: float = 0.0,
        outbound_silence_fill: bool = False,
        pacer_prebuffer_ms: float = 80,
        pacer_jitter_headroom_ms: float = 60,
    ) -> None:
        self._aiosipua = import_aiosipua()
        self._rtp_bridge = import_rtp_bridge()

        self._local_sip_addr = local_sip_addr
        self._local_rtp_ip = local_rtp_ip
        self._advertised_ip = advertised_ip
        self._rtp_port_start = rtp_port_start
        self._rtp_port_end = rtp_port_end
        self._supported_codecs = supported_codecs or [PT_G722, PT_PCMU, PT_PCMA]
        self._dtmf_payload_type = dtmf_payload_type
        self._user_agent = user_agent
        self._server_name = server_name
        self._jitter_capacity = jitter_capacity
        self._jitter_prefetch = jitter_prefetch
        self._skip_audio_gaps = skip_audio_gaps
        self._plc = plc
        self._cn = cn
        self._cn_payload_type = cn_payload_type
        self._playout = playout
        self._playout_max_delay_ms = playout_max_delay_ms
        self._duplicate_tx = duplicate_tx
        self._symmetric_rtp = symmetric_rtp
        self._rtp_inactivity_timeout = rtp_inactivity_timeout
        self._rtp_establishment_timeout = rtp_establishment_timeout
        self._max_sessions = max_sessions
        self._send_silence_on_answer = send_silence_on_answer
        self._outbound_silence_fill = outbound_silence_fill
        self._pacer_prebuffer_ms = pacer_prebuffer_ms
        self._pacer_jitter_headroom_ms = pacer_jitter_headroom_ms

        # Inbound authentication
        self._auth_users = auth_users
        self._auth_realm = auth_realm
        self._auth_nonces: dict[str, float] = {}
        # Optional callback-based credential lookup. Takes precedence over
        # ``auth_users`` when set. Returning ``None`` denies the user.
        # Installed at runtime via ``set_auth_resolver``.
        self._auth_resolver: Callable[[str], str | None] | None = None
        # Optional pre-accept filter. Runs after auth challenge, before
        # SDP / 200 OK. Returning a (status, reason) tuple rejects the
        # INVITE with that 4xx; returning None accepts. Installed at
        # runtime via ``set_invite_filter``.
        self._invite_filter: Callable[..., Any] | None = None

        # Outbound registration state
        self._registration: Any = None
        self._registration_task: asyncio.Task[None] | None = None
        self._registered = False

        # SIP components (created in start())
        self._transport: Any = None
        self._uas: Any = None
        self._uac: Any = None

        # Per-session state
        self._session_states: dict[str, SIPSessionState] = {}
        self._call_to_session: dict[str, str] = {}
        # call_id -> expiry monotonic timestamp. Populated by
        # _cleanup_session and consumed by _handle_bye to downgrade
        # log-level for the carrier-retransmit / cross-BYE race that
        # would otherwise produce noisy "BYE for unknown call_id"
        # warnings. Bounded by an opportunistic eviction in cleanup.
        self._recently_ended_call_ids: dict[str, float] = {}
        self._pending_reinvite_calls: dict[str, Any] = {}
        # Session ids claimed by an INVITE that is still being set up. The id
        # comes from the caller's X-Session-ID, so two INVITEs can name the
        # same one; this reserves it across the awaits in _handle_invite so
        # the second is refused rather than silently overwriting the first.
        self._reserved_session_ids: set[str] = set()
        # Strong references to in-flight INVITE tasks; a bare create_task()
        # result can be garbage-collected mid-flight.
        self._invite_tasks: set[asyncio.Task[None]] = set()
        self._setup_tasks: set[asyncio.Task[Any]] = set()
        self._closing = False
        self._close_task: asyncio.Task[None] | None = None

        # Callback registrations
        self._audio_played_callbacks: list[AudioPlayedCallback] = []
        self._audio_received_callback: AudioReceivedCallback | None = None
        self._audio_subscribers: list[AudioReceivedCallback] = []
        self._barge_in_callbacks: list[BargeInCallback] = []
        self._dtmf_callbacks: list[DTMFReceivedCallback] = []
        self._session_ready_callbacks: list[SessionReadyCallback] = []
        self._on_call_callback: CallCallback | None = None
        self._disconnect_callbacks: list[CallCallback] = []

        # Background tasks
        self._stats_task: asyncio.Task[None] | None = None

        # Protocol trace emitter
        self._trace_emitter: Callable[..., Any] | None = None

        # Port allocator
        self._available_ports: set[int] = set(range(rtp_port_start, rtp_port_end, 2))
        self._allocated_ports: set[int] = set()

        self._transport_addr_resolved = False

    @property
    def name(self) -> str:
        return "SIP"

    @property
    def capabilities(self) -> VoiceCapability:
        return VoiceCapability.DTMF_SIGNALING | VoiceCapability.INTERRUPTION

    # -------------------------------------------------------------------------
    # Lifecycle
    # -------------------------------------------------------------------------

    def _spawn_invite_handler(self, call: Any) -> None:
        """Run ``_handle_invite`` as a task, and never lose its failures.

        aiosipua calls this synchronously from the transport, so the work has
        to be handed to a task. Without a done-callback the task's exception —
        an exhausted RTP port pool raises here — surfaced only as asyncio's
        "Task exception was never retrieved" at garbage-collection time, with
        no call_id and nothing in the SIP log, while the caller waited out its
        own timer having received no final response.
        """
        if self._closing:
            call.reject(503, "Service Unavailable")
            return
        task = asyncio.get_running_loop().create_task(
            self._handle_invite(call), name=f"sip_invite:{call.call_id}"
        )
        self._invite_tasks.add(task)
        task.add_done_callback(self._invite_tasks.discard)
        task.add_done_callback(log_task_exception)

    async def start(self) -> None:
        """Start the SIP listener and prepare for incoming calls."""
        self._closing = False
        self._close_task = None
        transport_cls = self._aiosipua.UdpSipTransport
        uas_cls = self._aiosipua.SipUAS
        uac_cls = self._aiosipua.SipUAC

        self._transport = transport_cls(local_addr=self._local_sip_addr)
        self._uac = uac_cls(self._transport)
        self._uas = uas_cls(self._transport, user_agent=self._user_agent, uac=self._uac)

        self._uas.on_invite = self._spawn_invite_handler
        self._uas.on_reinvite = self._handle_reinvite
        self._uas.on_bye = self._handle_bye
        if hasattr(self._uas, "on_transfer_progress"):
            self._uas.on_transfer_progress = self._handle_transfer_progress
        # aiosipua releases its own state when a 2xx goes unacknowledged; this
        # is how we hear about it and release ours (RFC 3261 §13.3.1.4).
        # Without it, answering and never ACKing leaks a session and its port.
        self._uas.on_ack_timeout = self._handle_ack_timeout

        await self._uas.start()

        self._stats_task = asyncio.get_running_loop().create_task(
            self._audio_stats_loop(), name="sip_audio_stats"
        )
        logger.info(
            "SIP backend listening on %s:%d",
            self._local_sip_addr[0],
            self._local_sip_addr[1],
        )

    def _handle_transfer_progress(self, call_id: str, code: int, _reason: str) -> None:
        state = self._session_states.get(self._call_to_session.get(call_id, ""))
        if state is not None and 200 <= code < 700:
            result = state.transfer_result
            if result is not None and not result.done():
                result.set_result(code)

    async def blind_transfer(
        self, session: VoiceSession, target: str, *, timeout: float = 30.0
    ) -> int | None:
        """Send REFER on an established outbound call and wait for final NOTIFY.

        Return the final SIP status the NOTIFY reports, or None when no final
        NOTIFY arrived within *timeout* or the call ended first. A peer that
        refuses the REFER itself (403, 405, 501, ...) also yields None, and only
        once the full *timeout* has passed: the SIP stack does not report a
        REFER's final response. None therefore means the outcome is unknown:
        the peer may have refused the transfer, or carried it out and ended
        the call before its final NOTIFY arrived. Only a 2xx status confirms
        it.

        The caller owns the original leg and should disconnect it on confirmed
        success. Resolve and authorize the SIP URI before calling. One attempt
        per dialog because the progress callback identifies only the dialog.
        """
        if (
            not target.startswith(("sip:", "sips:"))
            or not target.partition(":")[2].strip("@")
            or not target.isascii()
            or not target.isprintable()
            or any(c.isspace() or c in "<>?" for c in target)
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("Invalid transfer destination or timeout")
        state = self._session_states.get(session.id)
        if state is None or state.outgoing_call is None or self._closing:
            raise RuntimeError("Transfer requires an active outbound call")
        if not hasattr(self._uac, "send_refer") or not hasattr(self._uas, "on_transfer_progress"):
            raise NotImplementedError("This SIP transport does not support REFER")
        if state.transfer_result is not None:
            raise RuntimeError("Transfer already requested")
        call = state.outgoing_call
        result: asyncio.Future[int | None] = asyncio.get_running_loop().create_future()
        state.transfer_result = result
        try:
            self._uac.send_refer(call.dialog, target, call.remote_addr)
            async with asyncio.timeout(timeout):
                return await result
        except TimeoutError:
            return None
        finally:
            if not result.done():
                result.cancel()

    async def close(self) -> None:
        """Disconnect all sessions, unregister, and stop UAS/transport."""
        if self._close_task is None:
            self._closing = True
            self._close_task = asyncio.create_task(self._close(), name="sip_close")
        await asyncio.shield(self._close_task)

    async def _close(self) -> None:
        pending = self._invite_tasks | self._setup_tasks
        for task in pending:
            if not task.done() and not task.cancelling():
                task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        # Cancel registration renewal
        await cancel_and_wait(self._registration_task)
        self._registration_task = None

        # Unregister (expires=0) if currently registered — best effort,
        # the 200 may race the transport shutdown
        if self._registered and self._registration is not None:
            try:
                self._registration.unregister()
            except Exception:
                logger.debug("Failed to unregister on close", exc_info=True)
            self._registered = False
        self._registration = None

        await cancel_and_wait(self._stats_task)
        self._stats_task = None

        errors: list[Exception] = []
        for state in list(self._session_states.values()):
            errors.extend(await self._shutdown_session(state))

        if self._uas is not None:
            try:
                await self._uas.stop()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise ExceptionGroup("SIP backend shutdown failed", errors)
        logger.info("SIP backend closed")

    async def _shutdown_session(self, state: SIPSessionState) -> list[Exception]:
        """Collect a session's failures so shutdown still releases every socket."""
        errors: list[Exception] = []
        try:
            await self.disconnect(state.session)
        except Exception as exc:
            errors.append(exc)
        if self._session_states.get(state.session.id) is not state:
            return errors
        try:
            await self._close_session_media(state.session, state.call_session)
        except Exception as exc:
            errors.append(exc)
        return errors

    # -------------------------------------------------------------------------
    # Callbacks
    # -------------------------------------------------------------------------

    def set_trace_emitter(self, emitter: Callable[..., Any] | None) -> None:
        self._trace_emitter = emitter

    @property
    def supports_playback_callback(self) -> bool:
        """Report RTP emission and the estimated remote playback boundary."""
        return True

    def on_audio_played(self, callback: AudioPlayedCallback) -> Callable[[], None]:
        return subscribe_callback(self._audio_played_callbacks, wrap_async(callback))

    def on_audio_received(self, callback: AudioReceivedCallback) -> None:
        self._audio_received_callback = callback

    def subscribe_audio_received(self, callback: AudioReceivedCallback) -> Callable[[], None]:
        """Subscribe alongside the primary audio handler without replacing it.

        Returns an idempotent unsubscribe function. SIP realtime adapters use
        this to share a listener without retaining chains of ended calls.
        """
        return subscribe_callback(self._audio_subscribers, wrap_async(callback))

    def on_session_ready(self, callback: SessionReadyCallback) -> None:
        self._session_ready_callbacks.append(callback)

    def on_barge_in(self, callback: BargeInCallback) -> None:
        self._barge_in_callbacks.append(callback)

    def on_dtmf_received(self, callback: DTMFReceivedCallback) -> DTMFReceivedCallback:
        """Register a callback for inbound DTMF digits (RFC 4733)."""
        self._dtmf_callbacks.append(wrap_async(callback))
        return callback

    def on_call(self, callback: CallCallback) -> CallCallback:
        """Register a callback for incoming SIP calls.

        Fired after the INVITE has been accepted and the RTP session is
        active.  Accepts both sync and async callbacks.  Can be used as
        a decorator::

            @backend.on_call
            async def handle_call(session):
                await kit.process_inbound(
                    parse_voice_session(session, channel_id="voice")
                )
        """
        self._on_call_callback = wrap_async(callback)
        return callback

    def on_call_disconnected(self, callback: CallCallback) -> CallCallback:
        """Register a callback for remote BYE (call hangup).

        In SIP, call disconnect and client disconnect are the same event
        (a BYE terminates the dialog).  Callbacks registered here and via
        :meth:`on_client_disconnected` share the same list and are all
        fired on any disconnect.  Do not register the same function via
        both methods.
        """
        self._disconnect_callbacks.append(wrap_async(callback))
        return callback

    def on_client_disconnected(self, callback: TransportDisconnectCallback) -> Callable[[], None]:
        """Register callback for client disconnection (base-class API).

        In SIP, this is equivalent to :meth:`on_call_disconnected` — both
        register into the same callback list.  Fired on remote BYE or
        RTP inactivity timeout.
        """
        return subscribe_callback(self._disconnect_callbacks, wrap_async(callback))
