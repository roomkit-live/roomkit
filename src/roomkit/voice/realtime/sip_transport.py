"""SIP-based realtime audio transport.

Bridges a :class:`~roomkit.voice.backends.sip.SIPVoiceBackend` to the
:class:`~roomkit.voice.backends.base.VoiceBackend` interface so that incoming SIP calls can
be wired to a :class:`~roomkit.channels.realtime_voice.RealtimeVoiceChannel`
(e.g. Gemini Live, OpenAI Realtime).

Audio passes through without resampling — sample-rate conversion is
handled by :class:`RealtimeVoiceChannel` via its ``transport_sample_rate``
parameter.

Requires ``roomkit[sip]``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from typing import Any

from roomkit.core.callbacks import subscribe_callback
from roomkit.core.task_utils import log_task_exception
from roomkit.voice.backends.base import (
    AudioPlayedCallback,
    AudioReceivedCallback,
    TransportDisconnectCallback,
    VoiceBackend,
)
from roomkit.voice.base import AudioChunk, VoiceSession, VoiceSessionState

logger = logging.getLogger("roomkit.voice.realtime.sip_transport")


class SIPRealtimeTransport(VoiceBackend):
    """Audio transport bridging SIP calls to a realtime voice provider.

    Accepts a :class:`~roomkit.voice.backends.sip.SIPVoiceBackend` and
    passes audio through without resampling.  Use
    ``RealtimeVoiceChannel(transport_sample_rate=...)`` for automatic
    sample-rate conversion.

    Playback callbacks report emitted RTP audio and an estimated drain
    boundary. The estimate accounts for the pacer's lead; the remote
    telephone's actual jitter buffer and speaker output are not observable.

    The ``connection`` argument to :meth:`accept` is the
    :class:`~roomkit.voice.base.VoiceSession` created by the SIP backend
    during INVITE handling.

    Args:
        backend: A started :class:`SIPVoiceBackend`.

    Example::

        backend = SIPVoiceBackend(...)
        transport = SIPRealtimeTransport(backend)

        realtime = RealtimeVoiceChannel(
            "realtime-voice",
            provider=gemini_provider,
            transport=transport,
            input_sample_rate=16000,
            output_sample_rate=24000,
            transport_sample_rate=8000,
        )
    """

    def __init__(self, backend: Any) -> None:
        self._backend = backend

        # Mapping: realtime_session_id -> VoiceSession (SIP session)
        self._voice_sessions: dict[str, Any] = {}
        # Mapping: realtime_session_id -> VoiceSession
        self._rt_sessions: dict[str, VoiceSession] = {}
        # Reverse mapping: voice_session_id -> realtime_session_id
        self._voice_to_rt: dict[str, str] = {}

        self._audio_callbacks: list[AudioReceivedCallback] = []
        self._playback_callbacks: list[AudioPlayedCallback] = []
        self._disconnect_callbacks: list[TransportDisconnectCallback] = []

        self._unsubscribers = [
            backend.subscribe_audio_received(self._on_sip_audio),
            backend.on_client_disconnected(self._on_sip_disconnect),
        ]
        if self.supports_playback_callback:
            self._unsubscribers.append(backend.on_audio_played(self._on_sip_playback))

    @property
    def name(self) -> str:
        return "SIPRealtimeTransport"

    @property
    def supports_playback_callback(self) -> bool:
        return bool(getattr(self._backend, "supports_playback_callback", False))

    async def wait_playback(self, session: VoiceSession) -> bool:
        voice_session = self._voice_sessions.get(session.id)
        if voice_session is None:
            return True
        return await self._backend.wait_playback(voice_session)

    def is_playing(self, session: VoiceSession) -> bool:
        voice_session = self._voice_sessions.get(session.id)
        return voice_session is not None and self._backend.is_playing(voice_session)

    def on_audio_played(self, callback: AudioPlayedCallback) -> Callable[[], None]:
        return subscribe_callback(self._playback_callbacks, callback)

    def _on_sip_playback(self, voice_session: VoiceSession, frame: Any) -> None:
        rt_id = self._voice_to_rt.get(voice_session.id)
        session = self._rt_sessions.get(rt_id) if rt_id is not None else None
        if session is None:
            return
        for callback in tuple(self._playback_callbacks):
            try:
                result = callback(session, frame)
                if hasattr(result, "__await__"):
                    task = asyncio.get_running_loop().create_task(result)
                    task.add_done_callback(log_task_exception)
            except Exception:
                logger.exception("Error in SIP playback callback for session %s", session.id)

    async def accept(self, session: VoiceSession, connection: Any) -> None:
        """Accept a SIP call as a realtime session.

        Args:
            session: The :class:`VoiceSession` created by the channel.
            connection: The :class:`VoiceSession` from the SIP backend.
        """
        voice_session = connection
        self._voice_sessions[session.id] = voice_session
        self._rt_sessions[session.id] = session
        self._voice_to_rt[voice_session.id] = session.id

        # Expose the negotiated codec sample rate so the channel can
        # create resamplers at the correct rate (16 kHz for G.722, 8 kHz
        # for G.711) instead of relying on a static transport_sample_rate.
        codec_rate = (
            self._backend.get_codec_rate(voice_session.id)
            if hasattr(self._backend, "get_codec_rate")
            else 8000
        )
        session.metadata["transport_sample_rate"] = codec_rate

        logger.info(
            "SIP realtime transport: accepted session %s (SIP %s, codec_rate=%d)",
            session.id,
            voice_session.id,
            codec_rate,
        )

    async def send_audio(
        self, session: VoiceSession, audio: bytes | AsyncIterator[AudioChunk]
    ) -> None:
        """Delegate audio delivery to the SIP backend's session pacer."""
        if not isinstance(audio, bytes):
            return
        voice_session = self._voice_sessions.get(session.id)
        # A SIP BYE can finish the leg while the realtime provider still
        # flushes its last audio and transcripts. Never reopen that media path.
        if voice_session is not None and voice_session.state != VoiceSessionState.ENDED:
            await self._backend.send_audio(voice_session, audio)

    async def send_message(self, session: VoiceSession, message: dict[str, Any]) -> None:
        """No-op — SIP has no metadata/signaling channel for JSON messages."""

    def end_of_response(self, session: VoiceSession) -> None:
        """Signal end of AI response to the backend pacer."""
        voice_session = self._voice_sessions.get(session.id)
        if voice_session is not None:
            self._backend.end_of_response(voice_session)

    def interrupt(self, session: VoiceSession) -> None:
        """Signal interruption — delegate to backend cancel_audio."""
        voice_session = self._voice_sessions.get(session.id)
        if voice_session is not None:
            task = asyncio.get_running_loop().create_task(
                self._backend.cancel_audio(voice_session)
            )
            task.add_done_callback(log_task_exception)

    async def disconnect(self, session: VoiceSession) -> None:
        """Disconnect a realtime session (does not send SIP BYE)."""
        voice_session = self._voice_sessions.pop(session.id, None)
        self._rt_sessions.pop(session.id, None)
        if voice_session is not None:
            self._voice_to_rt.pop(voice_session.id, None)
        logger.info("SIP realtime transport: disconnected session %s", session.id)

    def on_audio_received(self, callback: AudioReceivedCallback) -> Callable[[], None]:
        return subscribe_callback(self._audio_callbacks, callback)

    def on_client_disconnected(self, callback: TransportDisconnectCallback) -> Callable[[], None]:
        return subscribe_callback(self._disconnect_callbacks, callback)

    def set_trace_emitter(self, emitter: Any) -> None:
        """Forward trace emitter to the underlying SIP backend."""
        if hasattr(self._backend, "set_trace_emitter"):
            self._backend.set_trace_emitter(emitter)

    async def close(self) -> None:
        """Disconnect owned sessions and detach from the shared SIP listener."""
        for unsubscribe in self._unsubscribers:
            if unsubscribe is not None:
                unsubscribe()
        self._unsubscribers.clear()
        for session_id in list(self._rt_sessions.keys()):
            session = self._rt_sessions.get(session_id)
            if session:
                await self.disconnect(session)

    # -- Internal --

    def _on_sip_audio(self, voice_session: Any, frame: Any) -> None:
        """Forward audio only for sessions owned by this adapter."""
        rt_session_id = self._voice_to_rt.get(voice_session.id)
        if rt_session_id is None:
            return
        rt_session = self._rt_sessions.get(rt_session_id)
        if rt_session is None:
            return

        if frame.data:
            self._fire_audio_callbacks(rt_session, frame.data)

    def _on_sip_disconnect(self, voice_session: Any) -> None:
        """Translate SIP backend disconnect to realtime session disconnect."""
        rt_session_id = self._voice_to_rt.get(voice_session.id)
        if rt_session_id is None:
            return
        rt_session = self._rt_sessions.get(rt_session_id)
        if rt_session is not None:
            logger.info(
                "SIP disconnect → realtime session %s (SIP %s)",
                rt_session.id,
                voice_session.id,
            )
            self._fire_disconnect_callbacks(rt_session)

    def _fire_audio_callbacks(self, session: VoiceSession, audio: bytes) -> None:
        """Fire all registered audio callbacks (sync)."""
        for cb in tuple(self._audio_callbacks):
            try:
                result = cb(session, audio)
                if hasattr(result, "__await__"):
                    try:
                        loop = asyncio.get_running_loop()
                    except RuntimeError:
                        pass
                    else:
                        task = loop.create_task(result)
                        task.add_done_callback(log_task_exception)
            except Exception:
                logger.exception("Error in audio callback for session %s", session.id)

    def _fire_disconnect_callbacks(self, session: VoiceSession) -> None:
        """Fire all registered disconnect callbacks."""
        for cb in tuple(self._disconnect_callbacks):
            try:
                result = cb(session)
                if hasattr(result, "__await__"):
                    try:
                        loop = asyncio.get_running_loop()
                    except RuntimeError:
                        pass
                    else:
                        task = loop.create_task(result)
                        task.add_done_callback(log_task_exception)
            except Exception:
                logger.exception("Error in disconnect callback for session %s", session.id)
