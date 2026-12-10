"""NVIDIA PersonaPlex Realtime provider for speech-to-speech conversations.

Connects to a self-hosted PersonaPlex server via WebSocket, streaming
bidirectional audio using the PersonaPlex binary protocol (Opus-encoded).

PersonaPlex handles VAD, turn-taking, interruptions, and backchannels
natively via its Moshi architecture.  No tool calling or text injection
support — this is a pure conversational speech-to-speech model.

Requirements:
    pip install websockets 'sphn>=0.1.4,<0.2' numpy
    A running PersonaPlex server (GPU: A100/H100 recommended)
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import ssl
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlencode

from roomkit.core.exceptions import VoiceSessionEndedError
from roomkit.core.task_utils import cancel_and_wait
from roomkit.providers._url_refusal import masking_url_refusal_async
from roomkit.providers.personaplex.voices import VOICES as _VOICES
from roomkit.voice.base import VoiceSession, VoiceSessionState
from roomkit.voice.realtime.injection import VoiceInjectionResult
from roomkit.voice.realtime.provider import RealtimeVoiceProvider, VoiceInfo, placed_intent

# Optional dependency, enforced at connect time by _check_dependencies. The type
# checker reads the real module so the conversion paths below are not typed as
# possibly-None; runtime keeps the fallback that check tests for.
if TYPE_CHECKING:
    import numpy as np
else:
    try:
        import numpy as np
    except ImportError:
        np = None

logger = logging.getLogger("roomkit.providers.personaplex.realtime")

# PersonaPlex binary protocol message types
# The RMS below which a decoded frame is silence: -50 dBFS, under any speech
# and above the decoder's noise on the silent frames the server streams.
_SILENCE_FLOOR = 10 ** (-50 / 20)

_MSG_HANDSHAKE = 0x00
_MSG_AUDIO = 0x01
_MSG_TEXT = 0x02
_MSG_CONTROL = 0x03
_MSG_METADATA = 0x04
_MSG_ERROR = 0x05
_MSG_PING = 0x06

# Control actions (client → server)
_CTRL_START = 0x00
_CTRL_END_TURN = 0x01
_CTRL_PAUSE = 0x02
_CTRL_RESTART = 0x03

# PersonaPlex native sample rate
NATIVE_SAMPLE_RATE = 24000


@dataclass
class _SessionState:
    """Per-session state for a PersonaPlex connection."""

    session: VoiceSession
    ws: Any = None
    receive_task: asyncio.Task[None] | None = None
    opus_writer: Any = None
    opus_reader: Any = None
    responding: bool = False
    response_end_task: asyncio.Task[None] | None = None
    text_buffer: list[str] = field(default_factory=list)
    response_end_timeout: float = 1.0
    _logged_first_frame: bool = False


def _above_silence(pcm: Any) -> bool:
    """Whether the float PCM frame *pcm* is louder than the silence floor."""
    return bool(np.sqrt(np.mean(np.square(pcm, dtype=np.float64))) > _SILENCE_FLOOR)


class PersonaPlexRealtimeProvider(RealtimeVoiceProvider):
    """Realtime voice provider using NVIDIA PersonaPlex.

    Connects to a self-hosted PersonaPlex server via WebSocket,
    streaming audio bidirectionally with the binary protocol. The voice it
    returns is narrowband, nearly all its energy below 3.4 kHz: a property
    of the model, not of the transport, which carries 24 kHz end to end.

    PersonaPlex handles VAD, turn-taking, and response generation
    natively (Moshi architecture, 7B parameters).

    Requires ``websockets``, ``sphn``, and ``numpy`` packages.

    Available voice prompts (shipped with PersonaPlex):
        Natural: NATF0-3 (female), NATM0-3 (male)
        Varied:  VARF0-4 (female), VARM0-4 (male)

    Example::

        provider = PersonaPlexRealtimeProvider(
            server_url="wss://gpu-host:8998/api/chat",
        )
        provider.on_audio(handle_output_audio)
        provider.on_transcription(handle_transcription)

        await provider.connect(
            session,
            system_prompt="You are a helpful assistant.",
            voice="NATF2.pt",
        )

    Provider config keys (via ``provider_config`` dict):
        seed (int): Random seed for reproducibility (-1 = disabled).
        response_end_timeout (float): Seconds of silence before
            firing response_end (default 1.0).
    """

    def __init__(
        self,
        *,
        server_url: str = "wss://localhost:8998/api/chat",
        ssl_verify: bool = True,
        default_voice_prompt: str = "NATF2.pt",
        response_end_timeout: float = 1.0,
        seed: int = -1,
    ) -> None:
        super().__init__()
        self._server_url = server_url.rstrip("/")
        self._ssl_verify = ssl_verify
        self._default_voice_prompt = default_voice_prompt
        self._default_response_end_timeout = response_end_timeout
        self._default_seed = seed

        self._states: dict[str, _SessionState] = {}

    @property
    def name(self) -> str:
        return "PersonaPlexRealtimeProvider"

    @property
    def supports_tools(self) -> bool:
        """PersonaPlex's model calls no tool: the channel declares none to it."""
        return False

    @property
    def supports_mid_session_reconfigure(self) -> bool:
        """PersonaPlex sessions cannot be reconfigured in place.

        PersonaPlex takes its text prompt and voice when the connection opens, and has no
        in-band update: the base ``reconfigure`` would disconnect and reconnect,
        which starts a new conversation with none of the previous one. It has
        no tool calling either, so Tool Search and skills have nothing to
        expose on it mid-session.
        """
        return False

    @classmethod
    def available_voices(cls) -> list[VoiceInfo]:
        """Curated, offline catalog of NVIDIA PersonaPlex voice prompts."""
        return list(_VOICES)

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
        self._refuse_ended(session)
        import websockets  # lazy import

        self._ensure_deps()

        if tools:
            logger.warning("PersonaPlex does not support tool calling; tools ignored")
        if temperature is not None:
            logger.warning("PersonaPlex does not support temperature; ignored")

        pc = provider_config or {}
        voice_prompt = voice or pc.get("voice_prompt", self._default_voice_prompt)
        text_prompt = system_prompt or ""
        seed = pc.get("seed", self._default_seed)
        timeout = pc.get("response_end_timeout", self._default_response_end_timeout)

        url = self._build_url(voice_prompt, text_prompt, seed)
        ssl_ctx = self._build_ssl_context(url)

        with self._connecting_session_id(session):
            ws = await asyncio.wait_for(
                masking_url_refusal_async(
                    lambda: websockets.connect(url, ssl=ssl_ctx, max_size=2**20)
                ),
                timeout=30.0,
            )

            try:
                # Wait for server handshake (byte 0x00)
                handshake = await asyncio.wait_for(ws.recv(), timeout=60.0)
                if (
                    not isinstance(handshake, bytes)
                    or not handshake
                    or handshake[0] != _MSG_HANDSHAKE
                ):
                    msg = "PersonaPlex server did not send handshake"
                    raise ConnectionError(msg)
                # A disconnect during the handshake ended the session.
                self._refuse_ended(session)
            except BaseException:
                # The server serves one session at a time: a connect that
                # fails or is cancelled closes the socket it opened (RMK-2537).
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(ws.close(), timeout=2.0)
                raise

        import sphn  # lazy import

        state = _SessionState(
            session=session,
            ws=ws,
            opus_writer=sphn.OpusStreamWriter(NATIVE_SAMPLE_RATE),
            opus_reader=sphn.OpusStreamReader(NATIVE_SAMPLE_RATE),
            response_end_timeout=timeout,
        )
        self._states[session.id] = state

        session.state = VoiceSessionState.ACTIVE
        session.provider_session_id = session.id

        # Signal conversation start
        try:
            await ws.send(bytes([_MSG_CONTROL, _CTRL_START]))
        except BaseException:
            # A connect that fails or is cancelled frees the id (RMK-2501).
            await self._end_failed_connect(state)
            raise
        if self._states.get(session.id) is not state:
            # A disconnect took this connection during the send, and the id
            # may be a newer connection's: no reader for either (RMK-2510).
            return
        state.receive_task = self._session_task(
            self._receive_loop(state),
            name=f"personaplex_recv:{session.id}",
        )
        logger.info("PersonaPlex session connected: %s (voice=%s)", session.id, voice_prompt)

    async def send_audio(self, session: VoiceSession, audio: bytes) -> None:
        state = self._state_of(session)
        if state is None or state.ws is None:
            return
        # Convert int16 PCM to float32 for Opus encoder
        pcm = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
        # sphn.append_pcm returns encoded Ogg/Opus bytes directly;
        # also try read_bytes() for API compatibility across sphn versions.
        encoded = state.opus_writer.append_pcm(pcm)
        if not encoded:
            encoded = state.opus_writer.read_bytes()
        if encoded:
            await state.ws.send(bytes([_MSG_AUDIO]) + bytes(encoded))

    async def inject_text(
        self, session: VoiceSession, text: str, *, role: str = "user", silent: bool = False
    ) -> VoiceInjectionResult:
        role = placed_intent(self, role)  # An event's place (RFC §12.4).
        logger.warning(
            "PersonaPlex does not support text injection; ignored (session %s)", session.id
        )
        return VoiceInjectionResult(status="not_sent", reason="voice_injection_unsupported")

    async def submit_tool_result(self, session: VoiceSession, call_id: str, result: str) -> None:
        logger.warning(
            "PersonaPlex does not support tool calling; tool result ignored (session %s)",
            session.id,
        )

    async def interrupt(self, session: VoiceSession) -> None:
        state = self._state_of(session)
        if state is None or state.ws is None:
            return
        logger.debug("Sending pause control (session %s)", session.id)
        await state.ws.send(bytes([_MSG_CONTROL, _CTRL_PAUSE]))

    async def send_event(self, session: VoiceSession, event: dict[str, Any]) -> None:
        """Send a raw PersonaPlex protocol message.

        Supported event types:
            ``{"type": "control", "action": 0-3}`` — control message
            ``{"type": "ping"}`` — keepalive ping
        """
        state = self._state_of(session)
        if state is None or state.ws is None:
            return
        msg_type = event.get("type", "")
        if msg_type == "control":
            action = int(event.get("action", _CTRL_START))
            await state.ws.send(bytes([_MSG_CONTROL, action]))
        elif msg_type == "ping":
            await state.ws.send(bytes([_MSG_PING]))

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
        logger.info("PersonaPlex session disconnected: %s", session.id)

    async def _retire(self, state: _SessionState) -> None:
        """Close *state*'s connection, its records already off the session
        id: stop its receive loop, close its socket, tell its open response
        and its last words."""
        session = state.session
        if state.response_end_task is not None:
            state.response_end_task.cancel()
        await cancel_and_wait(state.receive_task, log_errors_to=logger)
        if state.ws is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(state.ws.close(), timeout=2.0)
        # Flush pending state before marking ended
        if state.responding:
            await self._fire(self._response_end_callbacks, session, label="response_end")
        if state.text_buffer:
            text = "".join(state.text_buffer)
            await self._fire(
                self._transcription_callbacks,
                session,
                text,
                "assistant",
                True,
                label="transcription",
            )

    async def _end_failed_connect(self, state: _SessionState) -> None:
        """Retire *state*, whose connect failed after it registered: its id
        goes, its socket closes, and its session ends unless it connected
        again meanwhile."""
        session = state.session
        if self._states.get(session.id) is not state:
            return
        del self._states[session.id]
        await self._retire(state)
        if not self._connected_again(session):
            session.state = VoiceSessionState.ENDED

    async def _end_lost_connection(self, state: _SessionState, code: str, message: str) -> None:
        """End the session of *state*, whose connection was lost, and report
        it as *code*. Its records go first, which frees the session id: a
        callback told of the loss can connect the session again (RMK-2501),
        which is then neither ended nor reported lost."""
        session = state.session
        if self._states.get(session.id) is not state:
            return
        logger.warning("WebSocket closed unexpectedly (session %s)", session.id)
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

    # -- Internal helpers --

    @staticmethod
    def _refuse_ended(session: VoiceSession) -> None:
        """Raise for a session that ended: nothing opens for it, and no id is
        held (RFC §12.1, RMK-2537)."""
        if session.state == VoiceSessionState.ENDED:
            raise VoiceSessionEndedError(
                f"Voice session {session.id} has ended; connect a new session for a "
                "reconnecting participant (RFC §12.1)."
            )

    @staticmethod
    def _ensure_deps() -> None:
        """Verify required optional dependencies are importable."""
        if np is None:
            msg = (
                "numpy is required for PersonaPlexRealtimeProvider. "
                "Install with: pip install numpy"
            )
            raise ImportError(msg)
        try:
            import sphn  # noqa: F401
        except ImportError as exc:
            msg = (
                "sphn is required for PersonaPlexRealtimeProvider (Opus codec). "
                "Install with: pip install 'sphn>=0.1.4,<0.2'"
            )
            raise ImportError(msg) from exc

    def _build_url(self, voice_prompt: str, text_prompt: str, seed: int) -> str:
        params: dict[str, str] = {
            "voice_prompt": voice_prompt,
            "text_prompt": text_prompt,
        }
        # Only include seed when explicitly set; PersonaPlex server has a
        # bug where presence of "seed" in query triggers a read from
        # request._state instead of request.query.
        if seed >= 0:
            params["seed"] = str(seed)
        return f"{self._server_url}?{urlencode(params, quote_via=quote)}"

    def _build_ssl_context(self, url: str) -> Any:
        if not url.startswith("wss://"):
            return None

        if self._ssl_verify:
            return ssl.create_default_context()
        # PersonaPlex default: self-signed certs
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return ctx

    # -- Receive loop --

    async def _receive_loop(self, state: _SessionState) -> None:
        session_id = state.session.id
        try:
            async for raw in state.ws:
                if not isinstance(raw, bytes) or not raw:
                    continue
                try:
                    await self._handle_message(state, raw[0], raw[1:])
                except Exception:
                    logger.exception("Error handling message (session %s)", session_id)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("PersonaPlex socket failed (session %s)", session_id, exc_info=True)
        await self._end_lost_connection(state, "connection_closed", "WebSocket closed")

    async def _handle_message(self, state: _SessionState, msg_type: int, payload: bytes) -> None:
        if self._retired(state):
            # A disconnect from a callback this loop ran took the connection,
            # and the id may be a newer one's: what the old socket still
            # yields is told to neither (RMK-2510).
            return
        dispatch = {
            _MSG_AUDIO: self._handle_audio,
            _MSG_TEXT: self._handle_text,
            _MSG_ERROR: self._handle_error,
            _MSG_METADATA: self._handle_metadata,
        }
        handler = dispatch.get(msg_type)
        if handler:
            await handler(state, payload)
        else:
            logger.debug("Unknown message type 0x%02x (session %s)", msg_type, state.session.id)

    async def _handle_audio(self, state: _SessionState, opus_data: bytes) -> None:
        if not opus_data:
            return
        # sphn.append_bytes returns decoded PCM directly in some versions;
        # in others it buffers and read_pcm() drains.  Try both.
        pcm_float = state.opus_reader.append_bytes(opus_data)
        if pcm_float is None or not hasattr(pcm_float, "shape") or pcm_float.shape[-1] == 0:
            pcm_float = state.opus_reader.read_pcm()
        heard = pcm_float is not None and hasattr(pcm_float, "shape") and pcm_float.shape[-1] > 0
        # The server answers every frame it reads with one, silence included:
        # only a frame above the silence floor is the model speaking, and
        # opens or prolongs its response (RMK-2539).
        speaking = heard and _above_silence(pcm_float)
        if speaking and not state.responding:
            state.responding = True
            await self._fire(self._response_start_callbacks, state.session, label="response_start")
            if self._retired(state):
                return
        if heard:
            if not state._logged_first_frame:
                state._logged_first_frame = True
                logger.info(
                    "First audio frame: %d samples, shape=%s (session %s)",
                    pcm_float.shape[-1],
                    pcm_float.shape,
                    state.session.id,
                )
            pcm_int16 = (pcm_float * 32768.0).clip(-32768, 32767).astype(np.int16)
            await self._fire(
                self._audio_callbacks, state.session, pcm_int16.tobytes(), label="audio"
            )
        if speaking:
            self._schedule_response_end(state)

    async def _handle_text(self, state: _SessionState, payload: bytes) -> None:
        token = payload.decode("utf-8", errors="replace")
        state.text_buffer.append(token)
        text = "".join(state.text_buffer)
        await self._fire(
            self._transcription_callbacks,
            state.session,
            text,
            "assistant",
            False,
            label="transcription",
        )
        if self._retired(state):
            return
        if not state.responding:
            state.responding = True
            await self._fire(self._response_start_callbacks, state.session, label="response_start")
        self._schedule_response_end(state)

    async def _handle_error(self, state: _SessionState, payload: bytes) -> None:
        error_msg = payload.decode("utf-8", errors="replace")
        logger.error("[PersonaPlex] error: %s (session %s)", error_msg, state.session.id)
        await self._fire(
            self._error_callbacks, state.session, "server_error", error_msg, label="error"
        )

    async def _handle_metadata(self, state: _SessionState, payload: bytes) -> None:
        logger.debug("[PersonaPlex] metadata: %s (session %s)", payload[:200], state.session.id)

    # -- Response end debounce --

    def _retired(self, state: _SessionState) -> bool:
        """Whether *state*'s connection was taken off its session id: its
        disconnect, from a callback its receive loop ran, has run."""
        return self._states.get(state.session.id) is not state

    def _schedule_response_end(self, state: _SessionState) -> None:
        if self._retired(state):
            # Its teardown ended the response: none is left to time.
            return
        if state.response_end_task is not None:
            state.response_end_task.cancel()
        state.response_end_task = asyncio.create_task(
            self._delayed_response_end(state),
            name=f"personaplex_resp_end:{state.session.id}",
        )

    async def _delayed_response_end(self, state: _SessionState) -> None:
        await asyncio.sleep(state.response_end_timeout)
        if state.responding:
            state.responding = False
            if state.text_buffer:
                text = "".join(state.text_buffer)
                state.text_buffer.clear()
                await self._fire(
                    self._transcription_callbacks,
                    state.session,
                    text,
                    "assistant",
                    True,
                    label="transcription",
                )
            await self._fire(self._response_end_callbacks, state.session, label="response_end")
