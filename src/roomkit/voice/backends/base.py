"""VoiceBackend abstract base class."""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable
from typing import TYPE_CHECKING, Any

from roomkit.voice.base import (
    AudioChunk,
    BargeInCallback,
    VoiceCapability,
    VoiceSession,
)

if TYPE_CHECKING:
    from types import TracebackType

# Callback type for raw audio from the transport.
# VoiceChannel backends deliver AudioFrame; realtime transports deliver bytes.
AudioReceivedCallback = Callable[["VoiceSession", Any], Any]

# Callback type for audio as it is played through the speaker.
# Fired at playback time (time-aligned with actual speaker output) so AEC
# can use the reference to cancel echo accurately.
AudioPlayedCallback = Callable[["VoiceSession", Any], Any]

# Callback for a transport-level AEC's debug frames (RFC §12.3.15):
# (session, stage, frame), stage "transport_raw" or "aec_reference".
AECTapCallback = Callable[["VoiceSession", str, Any], Any]

# Callback for when a session's audio path becomes live
SessionReadyCallback = Callable[["VoiceSession"], Any]

# Callback for client disconnection
TransportDisconnectCallback = Callable[["VoiceSession"], Any]

# Callback for speaker change (diarization) events
SpeakerChangeCallback = Callable[["VoiceSession", Any], Any]

logger = logging.getLogger("roomkit.voice.backend")


class _ChunkSource(AsyncIterator[AudioChunk]):
    """The chunks a backend plays, remembering the exception their stream raised."""

    def __init__(self, chunks: AsyncIterator[AudioChunk]) -> None:
        self._chunks = chunks
        self.failure: Exception | None = None

    def __aiter__(self) -> _ChunkSource:
        return self

    async def __anext__(self) -> AudioChunk:
        try:
            return await anext(self._chunks)
        except StopAsyncIteration:
            raise
        except Exception as exc:
            self.failure = exc
            raise


class PlaybackErrors:
    """Log and absorb a backend's own errors while it plays, never its stream's.

    An exception raised by the stream ``send_audio`` reads (the TTS provider's,
    or a chunk the VoiceChannel refused) belongs to the caller (RFC section
    12.2): it leaves the block even when the backend caught it on the way. The
    backend's own errors, its transport's, are logged with *message* and end
    the block quietly. A cancellation is never touched::

        with PlaybackErrors(logger, "Error sending audio to %s", session.id) as playback:
            async for chunk in playback.watch(audio):
                ...
    """

    def __init__(self, log: logging.Logger, message: str, *args: object) -> None:
        self._log = log
        self._message = message
        self._args = args
        self._source: _ChunkSource | None = None

    def watch(self, chunks: AsyncIterator[AudioChunk]) -> _ChunkSource:
        """The stream to read, so its failure is told apart from the backend's."""
        self._source = _ChunkSource(chunks)
        return self._source

    def __enter__(self) -> PlaybackErrors:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool:
        if exc is not None and not isinstance(exc, Exception):
            return False  # a cancellation, never touched
        failure = self._source.failure if self._source is not None else None
        if failure is not None and failure is not exc:
            raise failure
        if failure is not None or exc is None:
            return False
        self._log.error(self._message, *self._args, exc_info=exc)
        return True


class VoiceBackend(ABC):
    """Abstract base class for voice transport backends.

    VoiceBackend handles the transport layer for real-time audio:
    - Managing voice session connections
    - Streaming audio to/from clients
    - Delivering raw inbound audio frames via on_audio_received

    The backend is framework-agnostic and a pure transport — all audio
    intelligence (VAD, denoising, diarization) is handled by the
    AudioPipeline.

    Example usage:
        backend = WebRTCVoiceBackend()

        # Register raw audio callback
        backend.on_audio_received(handle_audio_frame)

        # Connect a participant
        session = await backend.connect("room-1", "user-1", "voice-channel")

        # Stream audio to the client
        await backend.send_audio(session, audio_chunks)

        # Disconnect
        await backend.disconnect(session)
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Backend name (e.g., 'webrtc', 'websocket', 'livekit')."""
        ...

    @property
    def auto_connect(self) -> bool:
        """Whether ``attach_channel`` should auto-create a session.

        Returns ``True`` for single-user backends (local mic, single-user
        FastRTC) where the developer IS the participant.  Returns ``False``
        for server backends (SIP, RTP, WebRTC) that accept external
        connections.
        """
        return False

    async def connect(
        self,
        room_id: str,
        participant_id: str,
        channel_id: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> VoiceSession:
        """Create a new voice session for a participant.

        Backends that initiate connections (VoiceChannel path) override
        this.  Backends that receive external connections (realtime
        transport path) override :meth:`accept` instead.

        Args:
            room_id: The room to join.
            participant_id: The participant's ID.
            channel_id: The voice channel ID.
            metadata: Optional session metadata.

        Returns:
            A VoiceSession representing the connection.
        """
        raise NotImplementedError(f"{self.name} does not implement connect()")

    @abstractmethod
    async def disconnect(self, session: VoiceSession) -> None:
        """End a voice session.

        Args:
            session: The session to disconnect.
        """
        ...

    @abstractmethod
    async def send_audio(
        self,
        session: VoiceSession,
        audio: bytes | AsyncIterator[AudioChunk],
    ) -> None:
        """Send audio to a voice session.

        The audio is decoded 16-bit signed PCM: a VoiceChannel refuses a TTS
        chunk in another encoding before it gets here (RFC section 12.2), and
        encoding for the wire (G.711, Opus) is the backend's own work.

        An exception raised by the chunk stream (a TTS failing mid-sentence)
        is raised to the caller once the backend has stopped playing; the
        backend may log and absorb errors of its own transport. Reading the
        stream inside :class:`PlaybackErrors` does both.

        Args:
            session: The target session.
            audio: Raw audio bytes or an async iterator of AudioChunks
                for streaming.
        """
        ...

    def send_audio_sync(self, session: VoiceSession, chunk: AudioChunk) -> None:
        """Synchronously send a single audio chunk to a session.

        Used by the audio bridge for frame-by-frame forwarding from audio
        callback threads where ``await`` is not available.  Backends that
        support bridging SHOULD override this with an efficient
        implementation.  The default schedules the async ``send_audio()``
        on the event loop, which adds latency.

        Args:
            session: The target session.
            chunk: A single audio chunk to send.
        """
        from roomkit.core.task_utils import log_task_exception

        try:
            loop = asyncio.get_running_loop()
            task = loop.create_task(self.send_audio(session, chunk.data))
            task.add_done_callback(log_task_exception)
        except RuntimeError:
            logger.warning(
                "send_audio_sync: no event loop for session %s",
                session.id,
            )

    def get_session(self, session_id: str) -> VoiceSession | None:
        """Get a session by ID.

        Override for backends that track sessions internally.

        Args:
            session_id: The session ID to look up.

        Returns:
            The VoiceSession if found, None otherwise.
        """
        return None

    def list_sessions(self, room_id: str) -> list[VoiceSession]:
        """List all active sessions in a room.

        Override for backends that track sessions internally.

        Args:
            room_id: The room to list sessions for.

        Returns:
            List of active VoiceSessions in the room.
        """
        return []

    async def close(self) -> None:
        """Release backend resources.

        Override in subclasses that need cleanup.
        """

    # -------------------------------------------------------------------------
    # Capabilities
    # -------------------------------------------------------------------------

    @property
    def capabilities(self) -> VoiceCapability:
        """Declare supported capabilities.

        Override to enable features like interruption, barge-in, etc.
        By default, no optional capabilities are supported.

        Returns:
            Flags indicating supported capabilities.
        """
        return VoiceCapability.NONE

    @property
    def feeds_aec_reference(self) -> bool:
        """Whether this backend feeds AEC reference at the transport level.

        When True, the pipeline skips ``aec.feed_reference()`` in the
        outbound path to avoid double-feeding.  Transport-level feeding
        is preferred because it is time-aligned with actual speaker output
        (RFC §12.3.4).
        """
        return False

    # -------------------------------------------------------------------------
    # Raw audio delivery (pipeline integration)
    # -------------------------------------------------------------------------

    @property
    def audio_received_callback(self) -> AudioReceivedCallback | None:
        """Return the currently registered audio-received callback, if any."""
        return getattr(self, "_audio_received_callback", None)

    def on_audio_received(self, callback: AudioReceivedCallback) -> Callable[[], None] | None:
        """Register a callback for raw inbound audio frames.

        Backends supporting shared ownership return an idempotent unsubscribe
        function. Legacy implementations may return None. The same convention
        applies to playback and disconnect registrations.

        The pipeline or channel calls this to receive every audio frame
        produced by the transport.

        Args:
            callback: Function called with (session, audio_frame).
        """
        pass

    def on_session_ready(self, callback: SessionReadyCallback) -> None:
        """Register callback for when a session's audio path becomes live.

        Fired when the transport is ready to send/receive audio for a
        session (e.g. WebSocket connected, RTP socket active, mic stream
        started).  The VoiceChannel uses this together with
        ``bind_session`` to implement the dual-signal
        ``ON_SESSION_STARTED`` hook.

        Args:
            callback: Function called with ``(session)``.
        """

    # -------------------------------------------------------------------------
    # Barge-in support
    # -------------------------------------------------------------------------

    def on_barge_in(self, callback: BargeInCallback) -> None:
        """Register callback for barge-in detection.

        Only called if capabilities includes BARGE_IN.
        Backends should call this when user starts speaking while
        audio is being played (TTS interruption).

        Args:
            callback: Function called with (session).
        """

    def send_dtmf(self, session: VoiceSession, digit: str, duration_ms: int = 160) -> None:
        """Send a DTMF digit to the remote party.

        Sends an RFC 4733 telephone-event via RTP (out-of-band signaling).
        Only backends with ``DTMF_SIGNALING`` capability support this.

        Args:
            session: The voice session to send DTMF on.
            digit: The DTMF digit to send ('0'-'9', '*', '#', 'A'-'D').
            duration_ms: Duration of the tone in milliseconds (default 160).

        Raises:
            NotImplementedError: If the backend does not support sending DTMF.
        """
        raise NotImplementedError(f"{self.name} does not support send_dtmf()")

    async def cancel_audio(self, session: VoiceSession) -> bool:
        """Cancel ongoing audio playback for a session.

        Delegates to :meth:`interrupt` and returns ``True``.
        Subclasses may override for more nuanced behaviour.

        Args:
            session: The session to cancel audio for.

        Returns:
            True if audio was cancelled, False if nothing was playing.
        """
        self.interrupt(session)
        return True

    # -------------------------------------------------------------------------
    # Realtime transport methods
    # -------------------------------------------------------------------------

    async def accept(self, session: VoiceSession, connection: Any) -> None:
        """Bind an external connection to a session.

        Backends that receive connections from external sources (e.g.
        WebSocket, WebRTC, SIP) override this.  Backends that create
        their own connections override :meth:`connect` instead.

        Args:
            session: The voice session to bind.
            connection: Protocol-specific connection object.
        """
        raise NotImplementedError(f"{self.name} does not implement accept()")

    def interrupt(self, session: VoiceSession) -> None:
        """Signal interruption — flush outbound queue, stop playback."""

    def set_input_muted(self, session: VoiceSession, muted: bool) -> None:
        """Mute or unmute the input (microphone) for a session.

        Args:
            session: The session to mute/unmute.
            muted: ``True`` to mute, ``False`` to unmute.
        """

    def set_input_gated(self, session: VoiceSession, gated: bool) -> None:
        """Gate or un-gate audio input for primary speaker mode.

        When gated, audio is not forwarded to provider callbacks but
        may still be fed to a pipeline for diarization analysis.

        Args:
            session: The session to gate/un-gate.
            gated: ``True`` to gate, ``False`` to un-gate.
        """

    def on_client_disconnected(
        self, callback: TransportDisconnectCallback
    ) -> Callable[[], None] | None:
        """Register callback for client disconnection.

        Args:
            callback: Called with (session) when the client disconnects.
        """

    def on_speaker_change(self, callback: SpeakerChangeCallback) -> None:
        """Register callback for speaker change events.

        Args:
            callback: Called with (session, diarization_result).
        """

    def end_of_response(self, session: VoiceSession) -> None:
        """Signal end of an AI response for outbound pacing."""

    async def wait_playback(self, session: VoiceSession) -> bool:
        """Wait for queued response audio to play; return False if discarded.

        Call after the channel is idle (its EOR has reached the transport).
        Queued transports may override this with a response boundary so that
        continuous silence after the response does not keep the wait open.
        """
        while self.is_playing(session):
            await asyncio.sleep(0.02)
        return True

    def is_playing(self, session: VoiceSession) -> bool:
        """Check if audio is currently being sent to the session.

        Used for barge-in detection to know if interruption is possible.

        Args:
            session: The session to check.

        Returns:
            True if audio is currently playing, False otherwise.
        """
        return False  # Default: assume not playing

    # -------------------------------------------------------------------------
    # Speaker output notifications (for pipeline AEC)
    # -------------------------------------------------------------------------

    @property
    def supports_playback_callback(self) -> bool:
        """Whether this backend fires :meth:`on_audio_played` callbacks.

        When True, the pipeline can rely on playback-time AEC reference
        instead of generation-time feeding from ``process_outbound``.
        """
        return False

    def on_audio_played(self, callback: AudioPlayedCallback) -> Callable[[], None] | None:
        """Register a callback for audio frames as they are played.

        Called with each audio frame at the moment it is output by the
        speaker, providing time-aligned reference for echo cancellation.
        The pipeline uses this to feed AEC reference at the correct time.

        Note:
            Callbacks may be invoked from the audio I/O thread —
            implementations must be thread-safe.
            A backend with a persistent output stream may mark the final
            drained frame with ``frame.metadata["playback_ended"] = True``:
            the physical end of the response.  A pipeline AEC is bypassed
            there unless the backend also sets
            ``frame.metadata["reference_continues"] = True``, saying it
            reports every played block between responses too (silence
            included); the canceller then runs on that silent reference
            until the stream ends (RFC §12.3.4).

        Args:
            callback: Function called with (session, audio_frame).
        """

    def on_aec_tap(self, callback: AECTapCallback) -> Callable[[], None] | None:
        """Register a callback for this transport's own echo cancellation, for
        debug taps (RFC §12.3.15).

        A backend that cancels echo itself (``feeds_aec_reference``) calls it for
        every captured frame with ``"transport_raw"`` (the frame before its AEC)
        and ``"aec_reference"`` (the reference its AEC received meanwhile, silence
        where none), both the captured frame's length, so they align with the
        pipeline's ``raw`` sample for sample. It calls it on the event loop, never
        on an audio I/O thread. Default: no such frames.

        Args:
            callback: Function called with (session, stage, audio_frame).
        """

    # -------------------------------------------------------------------------
    # Protocol trace
    # -------------------------------------------------------------------------

    def set_trace_emitter(
        self,
        emitter: Callable[..., Any] | None,
    ) -> None:
        """Set a callback for emitting protocol traces.

        Called by the owning channel when trace observers are registered.
        Implementations should store the emitter and call it at key
        protocol points (e.g. INVITE, BYE for SIP).

        Args:
            emitter: The channel's :meth:`emit_trace` method, or ``None``
                to disable.
        """

    async def send_transcription(
        self, session: VoiceSession, text: str, role: str = "user"
    ) -> None:
        """Send transcription text to the client for UI display.

        Optional method for backends that support sending text updates.

        Args:
            session: The voice session to send to.
            text: The transcribed or response text.
            role: Either "user" (transcription) or "assistant" (AI response).
        """
        pass
