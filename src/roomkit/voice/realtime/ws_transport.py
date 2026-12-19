"""WebSocket-based realtime audio transport."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
from collections.abc import AsyncIterator
from typing import Any, Literal

from roomkit.core.task_utils import cancel_and_wait
from roomkit.voice._limits import MAX_INBOUND_AUDIO_FRAME_BYTES, b64_within_limit
from roomkit.voice.auth import AuthCallback
from roomkit.voice.backends.base import (
    AudioReceivedCallback,
    TransportDisconnectCallback,
    VoiceBackend,
)
from roomkit.voice.base import AudioChunk, VoiceSession

try:  # websockets is optional; a send on a socket its peer closed is a normal end
    from websockets.exceptions import ConnectionClosed

    _CONNECTION_CLOSED: tuple[type[Exception], ...] = (ConnectionClosed,)
except ImportError:
    _CONNECTION_CLOSED = ()

logger = logging.getLogger("roomkit.voice.realtime.ws_transport")


class WebSocketRealtimeTransport(VoiceBackend):
    """Concrete WebSocket-based audio transport.

    Protocol (audio is PCM16 little-endian mono, at the channel's input rate
    from the client and its output rate to it, e.g. 16 kHz in and 24 kHz out
    with Gemini Live):
    - Client sends: raw binary frames, or ``{"type": "audio", "data": "<base64 PCM>"}``
    - Server sends (``audio_format="binary"``, the default): raw binary frames
    - Server sends (``audio_format="base64_json"``): ``{"type": "audio", "data": "<base64 PCM>"}``
    - Server sends: ``{"type": "transcription", "text": "...", "role": "...", "is_final": true}``
    - Server sends: ``{"type": "speaking", "speaking": true, "who": "user"|"assistant"}``
    - Server sends: ``{"type": "clear_audio"}`` (barge-in: drop queued playback),
      ``{"type": "session_started"}`` and ``{"type": "session_ended"}``

    The connection object is a ``websockets`` server connection: it is
    iterated for incoming messages and ``send()`` takes bytes or text.
    ``roomkit-examples/python/realtime/realtime_voice_gemini.py`` serves one.

    Each accepted connection starts a background receive loop that
    decodes incoming audio and fires callbacks.

    Args:
        authenticate: Optional async callback to authenticate connections.
        audio_format: Outbound audio encoding. ``"base64_json"`` wraps
            audio in a JSON text frame; ``"binary"`` (default) sends raw bytes as a
            WebSocket binary frame (lower overhead, suitable for Web Audio API).

    Requires the ``websockets`` package.
    """

    def __init__(
        self,
        *,
        authenticate: AuthCallback | None = None,
        audio_format: Literal["binary", "base64_json"] = "binary",
    ) -> None:
        self._websockets: dict[str, Any] = {}  # session_id -> WebSocket
        self._receive_tasks: dict[str, asyncio.Task[None]] = {}
        self._audio_callbacks: list[AudioReceivedCallback] = []
        self._disconnect_callbacks: list[TransportDisconnectCallback] = []
        self._sessions: dict[str, VoiceSession] = {}  # session_id -> session
        self._authenticate = authenticate
        self._audio_format = audio_format

    @property
    def name(self) -> str:
        return "WebSocketRealtimeTransport"

    async def accept(self, session: VoiceSession, connection: Any) -> None:
        """Accept a WebSocket connection for the given session.

        Runs the optional ``authenticate`` callback before starting the
        receive loop. If authentication returns ``None``, a
        ``PermissionError`` is raised and the connection is rejected.

        Args:
            session: The realtime session.
            connection: A ``websockets`` WebSocket connection.

        Raises:
            PermissionError: If the ``authenticate`` callback rejects the
                connection (returns ``None``).
        """
        if self._authenticate is not None:
            try:
                auth_meta = await self._authenticate(connection)
            except PermissionError:
                raise
            except Exception as exc:
                logger.warning("Auth error for session %s: %s", session.id, exc)
                raise PermissionError("Authentication failed") from exc
            if auth_meta is None:
                raise PermissionError("Authentication rejected")
            session.metadata.update(auth_meta)

        self._websockets[session.id] = connection
        self._sessions[session.id] = session
        self._receive_tasks[session.id] = asyncio.create_task(
            self._receive_loop(session),
            name=f"ws_rt_recv:{session.id}",
        )

    async def send_audio(
        self,
        session: VoiceSession,
        audio: bytes | AsyncIterator[AudioChunk],
    ) -> None:
        if not isinstance(audio, bytes):
            return  # Streaming not supported in WS transport
        ws = self._websockets.get(session.id)
        if ws is None:
            return
        try:
            if self._audio_format == "binary":
                await ws.send(audio)
            else:
                message = json.dumps(
                    {
                        "type": "audio",
                        "data": base64.b64encode(audio).decode("ascii"),
                    }
                )
                await ws.send(message)
        except _CONNECTION_CLOSED:
            logger.debug("Not sending audio to session %s: connection is closed", session.id)
        except Exception:
            logger.exception("Error sending audio to session %s", session.id)

    async def send_message(self, session: VoiceSession, message: dict[str, Any]) -> None:
        """Send a JSON message to the connected client.

        Not part of the VoiceBackend ABC — accessed via getattr by the channel.
        """
        ws = self._websockets.get(session.id)
        if ws is None:
            return
        try:
            await ws.send(json.dumps(message))
        except _CONNECTION_CLOSED:
            # The channel says session_ended after the client hung up: the
            # expected end of a session, not an error.
            logger.debug("Not sending a message to session %s: connection is closed", session.id)
        except Exception:
            logger.exception("Error sending message to session %s", session.id)

    async def disconnect(self, session: VoiceSession) -> None:
        # Cancel receive task
        task = self._receive_tasks.pop(session.id, None)
        await cancel_and_wait(task, log_errors_to=logger)

        # Close WebSocket
        ws = self._websockets.pop(session.id, None)
        self._sessions.pop(session.id, None)
        if ws is not None:
            with contextlib.suppress(Exception):
                await ws.close()

    def on_audio_received(self, callback: AudioReceivedCallback) -> None:
        self._audio_callbacks.append(callback)

    def on_client_disconnected(self, callback: TransportDisconnectCallback) -> None:
        self._disconnect_callbacks.append(callback)

    async def close(self) -> None:
        """Close all connections."""
        for session_id in list(self._sessions.keys()):
            session = self._sessions.get(session_id)
            if session:
                await self.disconnect(session)

    async def _receive_loop(self, session: VoiceSession) -> None:
        """Background loop reading messages from the client WebSocket."""
        ws = self._websockets.get(session.id)
        if ws is None:
            return

        try:
            async for raw_message in ws:
                try:
                    if isinstance(raw_message, bytes):
                        # Raw binary audio — capped like the base64 path below.
                        # The cap is not decoration on either: this reads from
                        # an untrusted client, and under Starlette/FastAPI
                        # ``receive_bytes()`` has no size limit of its own (the
                        # ``websockets`` library's 1 MiB default does not apply).
                        if len(raw_message) > MAX_INBOUND_AUDIO_FRAME_BYTES:
                            logger.warning(
                                "Dropping oversized binary audio frame for session %s "
                                "(%d bytes > %d)",
                                session.id,
                                len(raw_message),
                                MAX_INBOUND_AUDIO_FRAME_BYTES,
                            )
                            continue
                        await self._fire_audio_callbacks(session, raw_message)
                        continue

                    data = json.loads(raw_message)
                    msg_type = data.get("type")

                    if msg_type == "audio":
                        audio_b64 = data.get("data", "")
                        if not b64_within_limit(audio_b64, MAX_INBOUND_AUDIO_FRAME_BYTES):
                            logger.warning(
                                "Dropping oversized audio frame for session %s", session.id
                            )
                            continue
                        audio_bytes = base64.b64decode(audio_b64)
                        await self._fire_audio_callbacks(session, audio_bytes)

                except (json.JSONDecodeError, KeyError, ValueError):
                    logger.warning("Invalid message from session %s", session.id)
                except Exception:
                    logger.exception("Error processing message from session %s", session.id)

        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("WebSocket closed for session %s", session.id)
        finally:
            # Fire disconnect callbacks
            for cb in self._disconnect_callbacks:
                try:
                    result = cb(session)
                    if hasattr(result, "__await__"):
                        await result
                except Exception:
                    logger.exception("Error in disconnect callback for session %s", session.id)

    async def _fire_audio_callbacks(self, session: VoiceSession, audio: bytes) -> None:
        """Fire all registered audio callbacks."""
        for cb in self._audio_callbacks:
            try:
                result = cb(session, audio)
                if hasattr(result, "__await__"):
                    await result
            except Exception:
                logger.exception("Error in audio callback for session %s", session.id)
