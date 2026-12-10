"""Anam AI Realtime provider — photorealistic avatar with audio+video output.

Connects to Anam's cloud pipeline via the ``anam`` SDK (WebRTC).
Anam handles STT → LLM → TTS → face animation and delivers
synchronized audio and video frames.

Requirements:
    pip install roomkit[anam]   # installs: anam, av, numpy
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from roomkit.core.task_utils import cancel_and_wait
from roomkit.providers._url_refusal import masking_url_refusal_async
from roomkit.providers.anam._convert import av_audio_to_pcm, av_video_to_frame
from roomkit.providers.anam.config import AnamConfig
from roomkit.voice.base import VoiceSession, VoiceSessionState
from roomkit.voice.realtime.injection import VoiceInjectionResult
from roomkit.voice.realtime.provider import (
    RealtimeAudioVideoProvider,
    RealtimeVideoCallback,
    placed_intent,
)

logger = logging.getLogger("roomkit.providers.anam.realtime")

# How long disconnect waits for Anam's WebRTC session to close. anam 0.11 can
# hang there for good once the mic track has run (aiortc's sender stop never
# returns), which would keep an application from shutting down.
CLOSE_TIMEOUT_S = 5.0

# Lazy-loaded optional dependencies
_anam_mod: Any = None
_np: Any = None


def _ensure_deps() -> None:
    """Verify required optional dependencies are importable."""
    global _anam_mod, _np
    if _anam_mod is None:
        try:
            import anam

            _anam_mod = anam
        except ImportError as exc:
            msg = "anam SDK is required for AnamRealtimeProvider. Install with: pip install anam"
            raise ImportError(msg) from exc
    if _np is None:
        try:
            import numpy as np

            _np = np
        except ImportError as exc:
            msg = "numpy is required for AnamRealtimeProvider. Install with: pip install numpy"
            raise ImportError(msg) from exc


@dataclass
class _SessionState:
    """Per-session state for an Anam connection."""

    session: VoiceSession
    client: Any = None
    # The context manager returned by client.connect()
    anam_ctx: Any = None
    # The session object from __aenter__
    anam_session: Any = None
    audio_task: asyncio.Task[None] | None = None
    video_task: asyncio.Task[None] | None = None
    responding: bool = False
    _closed: bool = False


class AnamRealtimeProvider(RealtimeAudioVideoProvider):
    """Realtime audio+video provider using Anam AI avatars.

    Connects to Anam's cloud pipeline via the ``anam`` Python SDK.
    The avatar renders a photorealistic talking head driven by the LLM
    response, delivering synchronized audio and video frames.

    Requires the ``anam``, ``av``, and ``numpy`` packages::

        pip install roomkit[anam]

    Example::

        from roomkit.providers.anam import AnamConfig, AnamRealtimeProvider

        provider = AnamRealtimeProvider(
            AnamConfig(api_key="ak-...", persona_id="my-persona")
        )
        provider.on_audio(handle_audio)
        provider.on_video(handle_video)

        await provider.connect(session, system_prompt="You are a helpful avatar.")

    Provider config keys (via ``provider_config`` dict):
        persona_id (str): Override persona for this session.
        enable_audio_passthrough (bool): Bypass Anam STT.
    """

    def __init__(self, config: AnamConfig) -> None:
        super().__init__()
        self._config = config
        self._states: dict[str, _SessionState] = {}
        self._input_sample_rate: int = 16000

        self._video_cbs: list[RealtimeVideoCallback] = []

    @property
    def name(self) -> str:
        return "AnamRealtimeProvider"

    @property
    def supports_tools(self) -> bool:
        """Anam's model calls no tool: the channel declares none to it."""
        return False

    @property
    def supports_mid_session_reconfigure(self) -> bool:
        """Anam sessions cannot be reconfigured in place.

        Anam takes its persona and system prompt when the session starts, and
        has no in-band update: the base ``reconfigure`` would disconnect and
        reconnect, which starts a new conversation with none of the previous
        one. It has no tool calling either, so Tool Search and skills have
        nothing to expose on it mid-session.
        """
        return False

    @property
    def model_name(self) -> str:
        """The LLM driving the avatar, when this side of the wire knows it.

        Only an inline persona names one (``llm_id``). A ``persona_id`` binds
        a persona configured in Anam Lab, whose model is not exposed here, so
        that case falls back to the default.
        """
        return self._config.llm_id or super().model_name

    # -- Connection lifecycle --------------------------------------------------

    async def connect(
        self,
        session: VoiceSession,
        *,
        system_prompt: str | None = None,
        voice: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        input_sample_rate: int = 16000,
        output_sample_rate: int = 24000,
        server_vad: bool = True,
        provider_config: dict[str, Any] | None = None,
    ) -> None:
        self._refuse_session_id_in_use(session, held=session.id in self._states)
        _ensure_deps()
        self._input_sample_rate = input_sample_rate

        pc = provider_config or {}
        persona_id = pc.get("persona_id", self._config.persona_id)
        prompt = system_prompt or self._config.system_prompt
        enable_passthrough = pc.get(
            "enable_audio_passthrough",
            self._config.enable_audio_passthrough,
        )

        # Build AnamClient with PersonaConfig.
        # persona_id → pre-defined persona (from Anam Lab).
        # avatar_id + voice_id + llm_id → ephemeral persona.
        pcfg_kwargs: dict[str, Any] = {
            "enable_audio_passthrough": enable_passthrough,
        }
        if persona_id:
            pcfg_kwargs["persona_id"] = persona_id
        if self._config.avatar_id:
            pcfg_kwargs["avatar_id"] = self._config.avatar_id
        if self._config.avatar_model:
            pcfg_kwargs["avatar_model"] = self._config.avatar_model
        if voice or self._config.voice_id:
            pcfg_kwargs["voice_id"] = voice or self._config.voice_id
        if self._config.llm_id:
            pcfg_kwargs["llm_id"] = self._config.llm_id
        if prompt:
            pcfg_kwargs["system_prompt"] = prompt
        if self._config.language_code:
            pcfg_kwargs["language_code"] = self._config.language_code

        pcfg = _anam_mod.PersonaConfig(**pcfg_kwargs)
        client = _anam_mod.AnamClient(
            api_key=self._config.api_key.get_secret_value(),
            persona_config=pcfg,
        )

        # client.connect() returns an async context manager; enter it
        # to get the session, and store the ctx for cleanup on disconnect.
        with self._connecting_session_id(session):
            anam_ctx = client.connect()
            try:
                # The SDK opens its signalling WebSocket here, through
                # websockets, which reads a proxy from the environment.
                anam_session = await asyncio.wait_for(
                    masking_url_refusal_async(anam_ctx.__aenter__),
                    timeout=self._config.timeout,
                )
            except Exception:
                logger.exception("Anam connect failed for session %s", session.id)
                raise

        state = _SessionState(
            session=session,
            client=client,
            anam_ctx=anam_ctx,
            anam_session=anam_session,
        )
        self._states[session.id] = state

        session.state = VoiceSessionState.ACTIVE
        session.provider_session_id = session.id

        # Start background consume loops for audio and video
        state.audio_task = self._session_task(
            self._audio_consume_loop(session.id),
            name=f"anam_audio:{session.id}",
        )
        state.video_task = self._session_task(
            self._video_consume_loop(session.id),
            name=f"anam_video:{session.id}",
        )

        logger.info(
            "Anam session connected: %s (persona=%s)",
            session.id,
            persona_id,
        )

    async def send_audio(self, session: VoiceSession, audio: bytes) -> None:
        state = self._state_of(session)
        if state is None or state.anam_session is None:
            return
        try:
            rate = self._input_sample_rate or 16000
            state.anam_session.send_user_audio(audio, rate, 1)
        except Exception:
            logger.debug("send_audio failed (session %s)", session.id, exc_info=True)

    async def inject_text(
        self, session: VoiceSession, text: str, *, role: str = "user", silent: bool = False
    ) -> VoiceInjectionResult:
        """Send text as the user, or have the avatar say an ``assistant`` line.

        ``send_message`` simulates user speech, which the LLM answers, so
        ``system`` and ``user`` both travel through it. An ``assistant`` line
        goes to ``talk``, which speaks the text verbatim and bypasses the LLM
        (RFC §12.4). Nothing adds context without output, so ``silent`` is
        refused.
        """
        role = placed_intent(self, role)  # An event's place (RFC §12.4).
        if silent:
            # send_message simulates user speech and can trigger avatar output.
            return VoiceInjectionResult(
                status="not_sent", reason="voice_silent_injection_unsupported"
            )
        state = self._state_of(session)
        if state is None or state.anam_session is None:
            return VoiceInjectionResult(
                status="not_sent", reason="voice_not_connected", retryable=True
            )
        try:
            if role == "assistant":
                await state.anam_session.talk(text)
            else:
                await state.anam_session.send_message(text)
        except Exception:
            logger.debug("inject_text failed (session %s)", session.id, exc_info=True)
            return VoiceInjectionResult(status="unknown", reason="voice_submission_unknown")
        return VoiceInjectionResult(status="sent")

    async def submit_tool_result(self, session: VoiceSession, call_id: str, result: str) -> None:
        logger.warning(
            "Anam does not support tool results; ignored (session %s)",
            session.id,
        )

    async def interrupt(self, session: VoiceSession) -> None:
        state = self._state_of(session)
        if state is None or state.anam_session is None:
            return
        try:
            state.anam_session.interrupt()
        except Exception:
            logger.debug("interrupt failed (session %s)", session.id, exc_info=True)

    async def disconnect(self, session: VoiceSession) -> None:
        state = self._states.get(session.id)
        if state is None or state.session is not session:
            # A disconnect acts on the connection of the session it is
            # handed only: the id may be a newer session's now (RMK-2510).
            session.state = VoiceSessionState.ENDED
            return
        del self._states[session.id]
        await self._retire(state)
        # The id went before the connection closed: a session connected
        # again meanwhile holds it through its new connection.
        if not self._connected_again(session):
            session.state = VoiceSessionState.ENDED
        logger.info("Anam session disconnected: %s", session.id)

    async def _retire(self, state: _SessionState) -> None:
        """Close *state*'s connection, its records already off the session
        id: stop its streams, end its open response, leave the SDK session."""
        session = state.session
        state._closed = True

        # Cancel consume tasks
        await cancel_and_wait(state.audio_task, state.video_task, log_errors_to=logger)

        # Flush pending response end
        if state.responding:
            await self._fire(self._response_end_callbacks, session, label="response_end")

        # Exit the async context manager (closes WebRTC session), bounded
        if state.anam_ctx is not None:
            try:
                await asyncio.wait_for(
                    state.anam_ctx.__aexit__(None, None, None), timeout=CLOSE_TIMEOUT_S
                )
            except TimeoutError:
                logger.warning(
                    "Anam session %s did not close within %.0f s; giving up on it",
                    session.id,
                    CLOSE_TIMEOUT_S,
                )
            except Exception:
                logger.debug("Anam session close failed: %s", session.id, exc_info=True)

    async def _end_lost_connection(self, state: _SessionState, code: str, message: str) -> None:
        """End the session of *state*, whose connection was lost, and report
        it as *code*. Its records go first, which frees the session id: a
        callback told of the loss can connect the session again (RMK-2501),
        which is then neither ended nor reported lost."""
        session = state.session
        if self._states.get(session.id) is not state:
            return
        logger.warning("Anam audio stream ended unexpectedly (session %s)", session.id)
        del self._states[session.id]
        await self._retire(state)
        if self._connected_again(session):
            return
        session.state = VoiceSessionState.ENDED
        await self._fire(self._error_callbacks, session, code, message, label="error")

    def _state_of(self, session: VoiceSession) -> _SessionState | None:
        """*session*'s connection; ``None`` when it has none, or when its id
        is another session's now: a call on a session whose connection is
        gone reaches no other (RMK-2521)."""
        state = self._states.get(session.id)
        if state is None or state.session is not session:
            return None
        return state

    def _connected_again(self, session: VoiceSession) -> bool:
        """Whether *session* holds its id again, through a new connection,
        once its old connection's records went."""
        current = self._states.get(session.id)
        return current is not None and current.session is session

    async def close(self) -> None:
        for sid in list(self._states):
            state = self._states.get(sid)
            if state:
                await self.disconnect(state.session)

    # -- Callback registration -------------------------------------------------

    def on_video(self, cb: RealtimeVideoCallback) -> None:
        self._video_cbs.append(cb)

    # -- Internal: consume loops -----------------------------------------------

    async def _audio_consume_loop(self, session_id: str) -> None:
        """Consume audio frames from Anam and fire audio callbacks."""
        state = self._states.get(session_id)
        if state is None or state.anam_session is None:
            return
        session = state.session

        try:
            async for av_frame in state.anam_session.audio_frames():
                if state._closed:
                    break

                # Signal response start on first audio frame
                if not state.responding:
                    state.responding = True
                    await self._fire(
                        self._response_start_callbacks, session, label="response_start"
                    )

                # Convert PyAV AudioFrame → PCM int16 bytes
                try:
                    pcm = self._av_audio_to_pcm(av_frame)
                except Exception:
                    logger.debug("Audio frame conversion failed", exc_info=True)
                    continue

                await self._fire(self._audio_callbacks, session, pcm, label="audio")
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("Anam audio stream failed (session %s)", session_id, exc_info=True)
        # The SDK also ends the stream on its own, once the audio track ends.
        await self._end_lost_connection(state, "audio_stream_closed", "Audio stream ended")

    async def _video_consume_loop(self, session_id: str) -> None:
        """Consume video frames from Anam and fire video callbacks."""
        state = self._states.get(session_id)
        if state is None or state.anam_session is None:
            return
        session = state.session
        frame_seq = 0

        try:
            async for av_frame in state.anam_session.video_frames():
                if state._closed:
                    break

                # Convert PyAV VideoFrame → RoomKit VideoFrame
                try:
                    video_frame = self._av_video_to_frame(av_frame, frame_seq)
                    frame_seq += 1
                except Exception:
                    logger.debug("Video frame conversion failed", exc_info=True)
                    continue

                await self._fire(self._video_cbs, session, video_frame, label="video")
        except asyncio.CancelledError:
            raise
        except Exception:
            if session.state == VoiceSessionState.ACTIVE and not state._closed:
                logger.warning("Anam video stream ended unexpectedly (session %s)", session_id)

    # -- Format conversion (delegated to _convert module) -----------------------

    @staticmethod
    def _av_audio_to_pcm(av_frame: Any) -> bytes:
        """Convert a PyAV AudioFrame to PCM int16 bytes."""
        return av_audio_to_pcm(av_frame, _np)

    @staticmethod
    def _av_video_to_frame(av_frame: Any, sequence: int = 0) -> Any:
        """Convert a PyAV VideoFrame to a RoomKit VideoFrame."""
        return av_video_to_frame(av_frame, sequence)
