"""SIP audio I/O, DTMF, diagnostics, and session lifecycle mixin."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from typing import Any, Protocol, runtime_checkable

from roomkit.core.task_utils import await_interruptible, log_task_exception
from roomkit.models.trace import ProtocolTrace
from roomkit.telemetry.base import Attr, SpanKind
from roomkit.telemetry.noop import NoopTelemetryProvider
from roomkit.telemetry.redaction import log_content
from roomkit.voice.audio_frame import AudioFrame
from roomkit.voice.backends._sip_types import (
    STATS_INTERVAL,
    SIPSessionState,
    _notify_disconnected,
    logger,
)
from roomkit.voice.base import AudioChunk, VoiceSession, VoiceSessionState
from roomkit.voice.pipeline.dtmf.base import DTMFEvent
from roomkit.voice.realtime.pacer import OutboundAudioPacer

__all__ = ["SIPAudioMixin"]


@runtime_checkable
class SIPAudioHost(Protocol):
    """Contract: capabilities a host class must provide for SIPAudioMixin.

    Attributes provided by the host's ``__init__``:
        _aiosipua: The aiosipua module (lazy-imported, no type stubs).
        _transport: The SIP UDP transport.
        _uac: The SIP User Agent Client.
        _rtp_inactivity_timeout: Seconds before RTP inactivity triggers disconnect.
        _rtp_establishment_timeout: Seconds a session may hold its port without
            ever receiving RTP before it is reaped.
        _session_states: Consolidated per-session state.
        _audio_received_callback: Callback for inbound audio frames.
        _dtmf_callbacks: Callbacks for DTMF digit events.
        _disconnect_callbacks: Callbacks for session disconnect.
        _trace_emitter: Protocol trace emitter callback.

    Cross-mixin methods (implemented elsewhere in the MRO):
        _cleanup_session: Remove all tracking state for a session (SIPCallingMixin).
        _log_task_exception: Done callback for fire-and-forget tasks (SIPCallingMixin).
    """

    _aiosipua: Any
    _transport: Any
    _uac: Any
    _rtp_inactivity_timeout: float
    _rtp_establishment_timeout: float
    _session_states: dict[str, SIPSessionState]
    _audio_received_callback: Any
    _audio_subscribers: list[Any]
    _dtmf_callbacks: list[Any]
    _disconnect_callbacks: list[Any]
    _trace_emitter: Any

    def _cleanup_session(self, session_id: str) -> None: ...

    @staticmethod
    def _log_task_exception(task: Any) -> None: ...


def _format_q850_reason(cause: int | None, text: str | None) -> str | None:
    """Build an RFC 3326 ``Reason`` header value for a Q.850 cause.

    Returns a header value like ``Q.850 ;cause=21 ;text="Call rejected"``
    when ``cause`` is provided, ``None`` otherwise. Quotes in the text
    are stripped to avoid breaking the header syntax.
    """
    if cause is None:
        return None
    if text:
        safe_text = text.replace('"', "").replace("\r", " ").replace("\n", " ").strip()
        return f'Q.850 ;cause={cause} ;text="{safe_text}"'
    return f"Q.850 ;cause={cause}"


class SIPAudioMixin:
    """Mixin providing audio I/O, DTMF, diagnostics, and session lifecycle.

    Host contract: :class:`SIPAudioHost`.
    """

    _aiosipua: Any
    _transport: Any
    _uac: Any
    _rtp_inactivity_timeout: float
    _rtp_establishment_timeout: float
    _session_states: dict[str, SIPSessionState]
    _audio_received_callback: Any
    _audio_subscribers: list[Any]
    _dtmf_callbacks: list[Any]
    _disconnect_callbacks: list[Any]
    _trace_emitter: Any
    _outbound_silence_fill: bool
    _audio_played_callbacks: list[Any]
    _pacer_prebuffer_ms: float
    _pacer_jitter_headroom_ms: float
    _cleanup_session: Any  # see SIPAudioHost — cross-mixin, from SIPCallingMixin
    _log_task_exception: Any  # see SIPAudioHost — cross-mixin, from SIPCallingMixin

    # -------------------------------------------------------------------------
    # Session lifecycle (VoiceBackend interface)
    # -------------------------------------------------------------------------

    async def connect(
        self,
        room_id: str,
        participant_id: str,
        channel_id: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> VoiceSession:
        """Return a pre-created session by metadata lookup."""
        metadata = metadata or {}
        session_id = metadata.get("session_id")
        state = self._session_states.get(session_id) if session_id else None
        if session_id and state is not None:
            session = state.session
            session.room_id = room_id
            session.channel_id = channel_id

            telemetry = getattr(self, "_telemetry", None) or NoopTelemetryProvider()
            with telemetry.span(
                SpanKind.BACKEND_CONNECT,
                "backend.connect",
                room_id=room_id,
                session_id=session_id,
                attributes={Attr.BACKEND_TYPE: "SIP"},
            ):
                pass  # SIP session pre-created during INVITE

            return session

        raise ValueError(
            "SIPVoiceBackend.connect() requires metadata['session_id'] "
            "matching a pre-created session from an incoming INVITE."
        )

    def _resolve_in_dialog_destination(self, call: Any) -> tuple[str, int]:
        """Pick the L4 destination for in-dialog requests on an inbound call.

        SIP routing rules say in-dialog requests (BYE, re-INVITE, INFO)
        go to the dialog's remote target — i.e. the Contact URI supplied
        by the remote party in the dialog-establishing INVITE — rather
        than the L3 source of the original packet. Through a NAT path
        (Docker bridge, carrier-side SBC) those addresses can diverge
        sharply: ``call.source_addr`` is the masqueraded outer address,
        whereas the Contact URI is the application-layer endpoint. We
        prefer the Contact, fall back to ``source_addr`` only when the
        dialog has no remote target (defensive — RFC 3261 dialogs always
        have one for an INVITE).
        """
        from aiosipua import parse_uri

        remote_target = getattr(call.dialog, "remote_target", "") or ""
        if remote_target:
            try:
                uri = parse_uri(remote_target)
                if uri.host:
                    return (uri.host, uri.port or 5060)
            except Exception:
                logger.debug("Failed to parse dialog remote_target %r", remote_target)
        return call.source_addr

    async def disconnect(
        self,
        session: VoiceSession,
        *,
        cause: int | None = None,
        text: str | None = None,
    ) -> None:
        """Disconnect a SIP session, sending BYE if the call is still active.

        Args:
            session: The session to tear down.
            cause: Optional Q.850 cause code (e.g. ``16`` Normal call
                clearing, ``21`` Call rejected) to attach as an RFC 3326
                ``Reason`` header on the BYE. When set, lets carriers
                distinguish a deliberate rejection from a generic hangup
                in CDRs and downstream IVR logic. Default ``None`` —
                no Reason header.
            text: Optional human-readable text for the Reason header.
                Ignored when ``cause`` is ``None``.

        For inbound calls, the dialog only reaches ``CONFIRMED`` once the
        ACK arrives — usually within 1 RTT after our 200 OK. If
        ``disconnect()`` is called from the ``on_call`` callback (e.g.
        an application-level routing decision rejects the call right
        after accept), we may beat the ACK and find the dialog still in
        ``EARLY``. We poll briefly so the BYE gets sent reliably; if
        ACK never arrives we log a warning and skip the BYE rather than
        sending it into an un-confirmed dialog.

        Inbound BYEs are built manually rather than via
        ``IncomingCall.hangup()`` for two reasons: (1) we need to attach
        custom headers (Reason), and (2) ``hangup()`` sends to the
        original L3 source address, which through a NAT path can diverge
        from the carrier's actual SIP listener — the dialog's
        ``remote_target`` Contact URI is the right destination.
        """
        state = self._session_states.get(session.id)
        call = state.incoming_call if state is not None else None
        out_call = state.outgoing_call if state is not None else None
        call_session = state.call_session if state is not None else None

        # Send BYE for incoming call
        if call is not None:
            try:
                from aiosipua import DialogState

                # Wait up to ~500 ms for the carrier ACK to land. One
                # network RTT is the usual case; the longer cap covers
                # bursty / lossy links. Polling instead of installing
                # an ACK callback keeps the patch local.
                initial_state = call.dialog.state
                waited_iterations = 0
                for _ in range(50):
                    if call.dialog.state == DialogState.CONFIRMED:
                        break
                    waited_iterations += 1
                    await asyncio.sleep(0.01)

                if call.dialog.state == DialogState.CONFIRMED:
                    # Build the BYE manually so we can route it to the
                    # carrier's Contact address rather than the L3 source
                    # of the original INVITE. ``IncomingCall.hangup()``
                    # uses ``self.source_addr`` which through a NAT path
                    # (Docker bridge, carrier-side SBC, etc.) is the
                    # masqueraded address — sending BYE there leaves the
                    # private network and never reaches the carrier's
                    # SIP listener. The dialog's ``remote_target`` was
                    # set from the INVITE's Contact header at dialog
                    # creation, so it points at the SIP application
                    # endpoint, not the L3 NAT mapping.
                    transport_local = call.transport.local_addr
                    bye = call.dialog.create_request(
                        "BYE",
                        via_host=transport_local[0],
                        via_port=transport_local[1],
                    )
                    bye.headers.set_single(
                        "Contact",
                        f"<sip:{transport_local[0]}:{transport_local[1]}>",
                    )
                    reason_header = _format_q850_reason(cause, text)
                    if reason_header is not None:
                        bye.headers.set_single("Reason", reason_header)

                    dest = self._resolve_in_dialog_destination(call)
                    call.transport.send(bye, dest)
                    call.dialog.terminate()

                    bye_first_line = bytes(bye).decode("latin-1", "replace").split("\r\n", 1)[0]
                    logger.info(
                        "SIP BYE sent for inbound session %s "
                        "(call_id=%s, initial_state=%s, waited=%dms, "
                        "source=%s, dest=%s, source_addr=%s, request=%r)",
                        session.id,
                        call.call_id,
                        initial_state,
                        waited_iterations * 10,
                        transport_local,
                        dest,
                        call.source_addr,
                        bye_first_line,
                    )

                    if self._trace_emitter is not None:
                        self._trace_emitter(
                            ProtocolTrace(
                                channel_id=session.channel_id,
                                direction="outbound",
                                protocol="sip",
                                summary="BYE (local hangup)",
                                raw=None,
                                metadata={"call_id": call.call_id},
                                session_id=session.id,
                                room_id=session.metadata.get("room_id"),
                            )
                        )
                else:
                    logger.warning(
                        "SIP disconnect: dialog still %s after 500ms wait "
                        "(call_id=%s, session=%s) — skipping BYE; carrier "
                        "may keep the call alive until its own timeout.",
                        call.dialog.state,
                        call.call_id,
                        session.id,
                    )
            except Exception:
                logger.exception("Failed to send BYE for session %s", session.id)

        # Send BYE for outgoing call
        if out_call is not None and self._uac is not None:
            out_call.hangup(self._uac)
            try:
                if self._trace_emitter is not None:
                    self._trace_emitter(
                        ProtocolTrace(
                            channel_id=session.channel_id,
                            direction="outbound",
                            protocol="sip",
                            summary="BYE (local hangup)",
                            raw=None,
                            metadata={"call_id": out_call.call_id},
                            session_id=session.id,
                            room_id=session.metadata.get("room_id"),
                        )
                    )
            except Exception:
                logger.exception("Failed to trace BYE for session %s", session.id)

        await self._close_session_media(session, call_session)
        logger.info("SIP session disconnected: session=%s", session.id)

    async def _close_session_media(self, session: VoiceSession, call_session: Any) -> None:
        """Close RTP before releasing its port; cleanup also stops playback."""
        try:
            if call_session is not None:
                # Like a remote BYE, snapshot before close() clears RTP stats.
                state = self._session_states.get(session.id)
                if state is not None:
                    state.audio_stats.sync_from_rtp(call_session.stats)
                await call_session.close()
        finally:
            self._cleanup_session(session.id)
            session.state = VoiceSessionState.ENDED

    def get_session(self, session_id: str) -> VoiceSession | None:
        state = self._session_states.get(session_id)
        return state.session if state is not None else None

    def list_sessions(self, room_id: str) -> list[VoiceSession]:
        return [
            st.session for st in self._session_states.values() if st.session.room_id == room_id
        ]

    def get_codec_rate(self, session_id: str) -> int:
        """Return the negotiated codec sample rate for a session (8000 or 16000)."""
        state = self._session_states.get(session_id)
        return state.codec_rate if state is not None else 8000

    # -------------------------------------------------------------------------
    # Audio diagnostics
    # -------------------------------------------------------------------------

    def _expiry_reason(self, sid: str, st: SIPSessionState, now: float) -> str | None:
        """Why this session should be reaped now, or ``None`` to keep it.

        Two distinct failures, because one clock cannot measure both. A call
        that fell silent is judged against its last inbound packet; a call
        that was answered and never sent one has no such timestamp, and is
        judged against when it was created. Without the second, a caller that
        takes the 200 OK and stays mute holds its RTP port, socket and RTCP
        task until the process exits — one leaked port per INVITE.
        """
        stats = st.audio_stats
        if (
            self._rtp_inactivity_timeout > 0
            and stats.inbound_packets > 0
            and (now - stats.inbound_last_ts) > self._rtp_inactivity_timeout
        ):
            idle = now - stats.inbound_last_ts
            return (
                f"RTP inactivity timeout: session={sid[:8]} idle={idle:.1f}s "
                f"(threshold={self._rtp_inactivity_timeout:.0f}s)"
            )
        if (
            self._rtp_establishment_timeout > 0
            and stats.inbound_packets == 0
            and (now - st.created_at) > self._rtp_establishment_timeout
        ):
            waited = now - st.created_at
            return (
                f"RTP never established: session={sid[:8]} waited={waited:.1f}s "
                f"(threshold={self._rtp_establishment_timeout:.0f}s)"
            )
        return None

    async def _expire_session(self, sid: str, st: SIPSessionState) -> None:
        """End the SIP dialog as well as RTP, preserving why the watchdog fired."""
        if self._session_states.get(sid) is not st:
            return
        session = st.session
        session.metadata["disconnect_reason"] = (
            "media_lost" if st.audio_stats.inbound_packets else "media_not_established"
        )
        try:
            async with asyncio.timeout(2):
                await self.disconnect(session)
        except Exception:
            # A failed BYE keeps the session tracked so the next stats pass retries.
            logger.exception("Failed to disconnect expired SIP session: %s", sid)
        finally:
            if session.state == VoiceSessionState.ENDED:
                _notify_disconnected(session, self._disconnect_callbacks)

    async def _audio_stats_loop(self) -> None:
        """Periodically log per-session audio diagnostics.

        Also detects RTP inactivity: if no inbound audio arrives for
        longer than ``rtp_inactivity_timeout`` seconds, the session is
        treated as a missed BYE and cleaned up automatically.
        """
        try:
            while True:
                await asyncio.sleep(STATS_INTERVAL)
                now = time.monotonic()
                inactive_sessions: list[tuple[str, SIPSessionState, str]] = []

                for sid, st in list(self._session_states.items()):
                    stats = st.audio_stats
                    rtp_info = ""
                    cs = st.call_session
                    if cs is not None:
                        rtp_stats = cs.stats
                        if rtp_stats:
                            recv = rtp_stats.get("packets_received", 0)
                            lost = rtp_stats.get("packets_lost", 0)
                            jitter = rtp_stats.get("jitter", 0.0)
                            stats.sync_from_rtp(rtp_stats)
                            rtp_info = (
                                f" rtp_recv={recv} rtp_lost={lost}"
                                f" concealed={stats.concealed_frames} jitter={jitter:.1f}"
                            )
                            if stats.has_remote_report:
                                rj_ms = stats.remote_jitter_units * 1000.0 / st.clock_rate
                                rtp_info += (
                                    f" remote_lost={stats.remote_packets_lost}"
                                    f" remote_loss={stats.remote_fraction_lost / 2.56:.1f}%"
                                    f" remote_jitter={rj_ms:.0f}ms"
                                )

                    in_dur = 0.0
                    if stats.inbound_packets > 1:
                        in_dur = stats.inbound_last_ts - stats.inbound_first_ts

                    out_dur = 0.0
                    if stats.outbound_frames > 1:
                        out_dur = stats.outbound_last_ts - stats.outbound_first_ts

                    logger.debug(
                        "SIP audio [%s] IN: pkts=%d bytes=%d gaps=%d"
                        " max_gap=%.0fms dur=%.1fs |"
                        " OUT: frames=%d bytes=%d dur=%.1fs"
                        " max_burst=%d calls=%d%s",
                        sid[:8],
                        stats.inbound_packets,
                        stats.inbound_bytes,
                        stats.inbound_gaps,
                        stats.inbound_max_gap_ms,
                        in_dur,
                        stats.outbound_frames,
                        stats.outbound_bytes,
                        out_dur,
                        stats.outbound_max_burst,
                        stats.outbound_calls,
                        rtp_info,
                    )

                    reason = self._expiry_reason(sid, st, now)
                    if reason is not None:
                        inactive_sessions.append((sid, st, reason))

                for sid, st, reason in inactive_sessions:
                    logger.warning("%s — forcing disconnect", reason)
                    await self._expire_session(sid, st)

        except asyncio.CancelledError:
            pass

    # -------------------------------------------------------------------------
    # Inbound audio / DTMF handlers
    # -------------------------------------------------------------------------

    def _make_audio_handler(self, session: VoiceSession) -> Any:
        """Create an on_audio callback bound to *session*."""
        state = self._session_states[session.id]
        stats = state.audio_stats

        def _on_audio(pcm_data: bytes, timestamp: int) -> None:
            now = time.monotonic()
            if stats.inbound_packets > 0:
                gap_ms = (now - stats.inbound_last_ts) * 1000
                if gap_ms > 40:
                    stats.inbound_gaps += 1
                if gap_ms > stats.inbound_max_gap_ms:
                    stats.inbound_max_gap_ms = gap_ms
            else:
                stats.inbound_first_ts = now
            stats.inbound_last_ts = now
            stats.inbound_packets += 1
            stats.inbound_bytes += len(pcm_data)

            if self._audio_received_callback is None and not self._audio_subscribers:
                return
            frame = AudioFrame(
                data=pcm_data,
                sample_rate=state.codec_rate,
                channels=1,
                sample_width=2,
            )
            callbacks = tuple(self._audio_subscribers)
            if self._audio_received_callback is not None:
                callbacks = (self._audio_received_callback, *callbacks)
            for callback in callbacks:
                try:
                    callback(session, frame)
                except Exception:
                    logger.exception("SIP inbound audio callback failed for %s", session.id)

        return _on_audio

    def _make_dtmf_handler(self, session: VoiceSession) -> Any:
        """Create an on_dtmf callback bound to *session*."""
        state = self._session_states[session.id]

        def _on_dtmf(digit: str, duration: int) -> None:
            duration_ms = (duration / state.clock_rate) * 1000
            event = DTMFEvent(digit=digit, duration_ms=duration_ms)
            for cb in self._dtmf_callbacks:
                cb(session, event)

        return _on_dtmf

    # -------------------------------------------------------------------------
    # Outbound DTMF
    # -------------------------------------------------------------------------

    def send_dtmf(self, session: VoiceSession, digit: str, duration_ms: int = 160) -> None:
        state = self._session_states.get(session.id)
        if state is None or state.call_session is None:
            logger.warning("send_dtmf: no call session for %s", session.id)
            return
        # The bridge defaults to timestamp zero for every event. Receivers
        # deduplicate those as a single key, even when the digits differ.
        rtp = getattr(state.call_session, "rtp_session", None)
        if rtp is None:
            state.call_session.send_dtmf(digit, duration_ms)
        else:
            timestamp = max(state.send_timestamp, state.dtmf_timestamp)
            rtp.send_dtmf(digit, duration_ms, timestamp=timestamp & 0xFFFFFFFF)
            state.dtmf_timestamp = timestamp + (duration_ms + 50) * state.clock_rate // 1000
        # Never the digit: it may be a PIN or a card number (RFC §17.6).
        logger.info("DTMF sent: duration=%dms, session=%s", duration_ms, session.id)

    # -------------------------------------------------------------------------
    # Outbound audio
    # -------------------------------------------------------------------------

    def send_audio_sync(self, session: VoiceSession, chunk: AudioChunk) -> None:
        """Synchronously send a single audio chunk via SIP/RTP."""
        state = self._session_states.get(session.id)
        if state is None or state.call_session is None:
            return
        sent = self._send_pcm_bytes(session, state.call_session, chunk.data)
        if sent:
            self._notify_sip_playback(session, sent, paced=False)

    def _ensure_pacer(self, session: VoiceSession) -> Any:
        """Return the existing pacer for *session*, or create one."""
        state = self._session_states[session.id]
        if state.pacer is not None:
            return state.pacer

        call_session = state.call_session

        sent_pcm = b""

        async def rtp_send(data: bytes) -> None:
            nonlocal sent_pcm
            sent_pcm = self._send_pcm_bytes(session, call_session, data)

        def on_audio(data: bytes, silence: bool) -> None:
            if sent_pcm:
                if not silence:
                    state.is_playing = True
                self._notify_sip_playback(session, sent_pcm, silence=silence)

        async def on_drain() -> None:
            generation = state.playback_generation
            try:
                # Finish a partial packet; padding is not assistant speech.
                if state.send_buffer and not pacer._interrupt_event.is_set():
                    valid = len(state.send_buffer)
                    padding = state.codec_rate // 50 * 2 - valid
                    final_pcm = self._send_pcm_bytes(session, call_session, b"\x00" * padding)
                    self._notify_sip_playback(session, final_pcm, played_bytes=valid)
                while generation == state.playback_generation:
                    remaining = state.playback_until - time.monotonic()
                    if remaining <= 0:
                        return
                    await asyncio.sleep(min(remaining, 0.02))
            except Exception:
                state.send_buffer.clear()
                raise
            finally:
                if generation == state.playback_generation:
                    state.is_playing = not pacer._queue.empty()
                    self._notify_sip_playback(session, b"", ended=True)

        pacer = OutboundAudioPacer(
            send_fn=rtp_send,
            sample_rate=state.codec_rate,
            prebuffer_ms=self._pacer_prebuffer_ms,
            jitter_headroom_ms=self._pacer_jitter_headroom_ms,
            fill_with_silence_when_idle=self._outbound_silence_fill,
            # A burst transfers the entire jitter buffer to the carrier.
            # Keep it here and bound the initial RTP lead by the headroom.
            pace_prebuffer=True,
        )
        pacer._set_playback_observer(on_audio, on_drain)
        state.pacer = pacer
        task = asyncio.get_running_loop().create_task(
            pacer.start(), name=f"sip_pacer_{session.id}"
        )
        task.add_done_callback(log_task_exception)
        return pacer

    async def send_audio(
        self,
        session: VoiceSession,
        audio: bytes | AsyncIterator[AudioChunk],
    ) -> None:
        state = self._session_states.get(session.id)
        if state is None or state.call_session is None:
            logger.warning("send_audio: no call session for %s", session.id)
            return

        pacer = self._ensure_pacer(session)

        if isinstance(audio, bytes):
            state.is_playing = True
            pacer.push(audio)
        else:
            state.is_playing = True
            task = asyncio.create_task(self._feed_stream(session, pacer, audio))
            state.playback_task = task
            try:
                # A playback interrupt ends the stream quietly; the caller's own
                # cancellation propagates, even though _feed_stream swallows
                # the cancellation it relays.
                await await_interruptible(task)
            finally:
                if state.playback_task is task:
                    state.playback_task = None
                    state.is_playing = False

    def _send_pcm_bytes(self, session: VoiceSession, call_session: Any, pcm_data: bytes) -> bytes:
        """Send PCM16 as RTP packets and return the samples actually transmitted."""
        state = self._session_states.get(session.id)
        if state is None:
            return b""

        codec_rate = state.codec_rate
        clock_rate = state.clock_rate
        pcm_samples_per_frame = codec_rate // 50
        bytes_per_frame = pcm_samples_per_frame * 2
        ts_increment = clock_rate // 50

        buf = state.send_buffer
        buf.extend(pcm_data)

        ts = state.send_timestamp

        now = time.monotonic()
        send_until = state.rtp_send_until
        if send_until is not None and len(buf) >= bytes_per_frame:
            # A pacer can send several frames ahead, then wait >100 ms.
            # Their duration already advances RTP time: only silence beyond
            # those samples is a gap, not the time since the last send call.
            gap = now - send_until
            if gap > 0.100:
                gap_ticks = round(gap * clock_rate)
                ts += gap_ticks
                logger.debug(
                    "RTP timestamp gap: %.0fms → +%d ticks (session %s)",
                    gap * 1000,
                    gap_ticks,
                    session.id[:8],
                )

        frames_this_call = 0
        sent: list[bytes] = []
        while len(buf) >= bytes_per_frame:
            frame = bytes(buf[:bytes_per_frame])
            call_session.send_audio_pcm(frame, ts)
            sent.append(frame)
            del buf[:bytes_per_frame]
            ts += ts_increment
            state.send_frame_count += 1
            frames_this_call += 1

        state.send_timestamp = ts
        if frames_this_call > 0:
            state.rtp_send_until = max(now, send_until or now) + frames_this_call / 50

        stats = state.audio_stats
        stats.outbound_calls += 1
        if frames_this_call > 0:
            if stats.outbound_frames == 0:
                stats.outbound_first_ts = now
            stats.outbound_last_ts = now
            stats.outbound_frames += frames_this_call
            stats.outbound_bytes += frames_this_call * bytes_per_frame
            if frames_this_call > stats.outbound_max_burst:
                stats.outbound_max_burst = frames_this_call

        return b"".join(sent)

    def _notify_sip_playback(
        self,
        session: VoiceSession,
        pcm: bytes,
        *,
        silence: bool = False,
        ended: bool = False,
        played_bytes: int | None = None,
        paced: bool = True,
    ) -> None:
        state = self._session_states.get(session.id)
        if state is None:
            return
        now = time.monotonic()
        if pcm and paced:
            state.playback_until = max(now, state.playback_until) + len(pcm) / (
                state.codec_rate * 2
            )
        frame = AudioFrame(
            data=pcm,
            sample_rate=state.codec_rate,
            metadata={
                "played_bytes": 0
                if silence
                else (len(pcm) if played_bytes is None else played_bytes),
                "playback_buffer_ms": max(0.0, (state.playback_until - now) * 1000)
                if paced
                else 0.0,
                "playback_ended": ended,
            },
        )
        for callback in tuple(self._audio_played_callbacks):
            try:
                callback(session, frame)
            except Exception:
                logger.exception("SIP playback callback failed for session %s", session.id)

    async def _feed_stream(
        self,
        session: VoiceSession,
        pacer: Any,
        chunks: AsyncIterator[AudioChunk],
    ) -> None:
        """Iterate TTS chunks, push to the session pacer, await flush."""
        try:
            chunk_count = 0
            total_bytes = 0
            max_gap_ms = 0.0
            t_start = time.monotonic()
            t_last = t_start

            async for chunk in chunks:
                state = self._session_states.get(session.id)
                if state is None or not state.is_playing:
                    break
                if chunk.data:
                    now = time.monotonic()
                    if chunk_count > 0:
                        gap_ms = (now - t_last) * 1000
                        if gap_ms > max_gap_ms:
                            max_gap_ms = gap_ms
                    t_last = now
                    chunk_count += 1
                    total_bytes += len(chunk.data)
                    pacer.push(chunk.data)

            dur = time.monotonic() - t_start
            state = self._session_states.get(session.id)
            codec_rate = state.codec_rate if state is not None else 8000
            audio_ms = total_bytes / (codec_rate * 2) * 1000
            logger.info(
                "TTS stream [%s]: %d chunks, %d bytes (%.0fms audio) in %.1fs, max_gap=%.0fms",
                session.id[:8],
                chunk_count,
                total_bytes,
                audio_ms,
                dur,
                max_gap_ms,
            )

            pacer.end_of_response()
            await pacer.wait_for_response_done()
        except asyncio.CancelledError:
            pass

    def end_of_response(self, session: VoiceSession) -> None:
        """Signal end of an AI response to the session pacer."""
        state = self._session_states.get(session.id)
        if state is not None and state.pacer is not None:
            state.pacer.end_of_response()

    async def send_transcription(
        self, session: VoiceSession, text: str, role: str = "user"
    ) -> None:
        """Log transcription text (no UI channel in SIP mode)."""
        label = "User" if role == "user" else "Assistant"
        log_content(logger, logging.INFO, "[%s] transcription", label, content=text)

    async def cancel_audio(self, session: VoiceSession) -> bool:
        state = self._session_states.get(session.id)
        if state is None:
            return False
        was_playing = state.is_playing
        state.playback_generation += 1
        state.playback_until = 0.0
        if state.pacer is not None:
            state.pacer.interrupt()
        self._notify_sip_playback(session, b"", ended=True)
        if was_playing:
            state.is_playing = False
            if state.playback_task is not None:
                state.playback_task.cancel()
                state.playback_task = None
            logger.info("Audio cancelled for session %s", session.id)
        state.send_buffer.clear()
        return was_playing

    async def wait_playback(self, session: VoiceSession) -> bool:
        """Wait through the latest EOR, including its final RTP packet's duration."""
        state = self._session_states.get(session.id)
        if state is None or state.pacer is None:
            return True
        return await state.pacer.wait_for_response_boundary()

    def is_playing(self, session: VoiceSession) -> bool:
        state = self._session_states.get(session.id)
        return state.is_playing if state is not None else False
