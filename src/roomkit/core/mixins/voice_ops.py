"""VoiceOpsMixin — voice and video session lifecycle."""

from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable
from uuid import uuid4

from roomkit.channels._session_ending import session_ended_data
from roomkit.channels.video import VideoChannel
from roomkit.channels.voice import VoiceChannel
from roomkit.core._participant_channels import record_reached
from roomkit.core.exceptions import (
    ChannelNotFoundError,
    ChannelNotRegisteredError,
    VoiceBackendNotConfiguredError,
    VoiceNotConfiguredError,
)
from roomkit.core.mixins.helpers import HelpersMixin
from roomkit.video.backends.av import AudioVideoBackend, CallVideoBackend
from roomkit.video.base import VideoSession

if TYPE_CHECKING:
    from roomkit.channels.base import Channel
    from roomkit.core.locks import RoomLockManager
    from roomkit.models.channel import ChannelBinding
    from roomkit.models.event import AudioContent
    from roomkit.recorder._room_recorder_manager import RoomRecorderManager
    from roomkit.store.base import ConversationStore
    from roomkit.voice.backends.base import VoiceBackend
    from roomkit.voice.base import TranscriptionResult, VoiceSession
    from roomkit.voice.stt.base import STTProvider
    from roomkit.voice.tts.base import TTSProvider

logger = logging.getLogger("roomkit.framework")


@runtime_checkable
class VoiceOpsHost(Protocol):
    """Contract: capabilities a host class must provide for VoiceOpsMixin.

    Attributes provided by the host's ``__init__``:
        _store: Conversation persistence backend.
        _channels: Registry of channel-id to :class:`Channel` instances.
        _voice: Default voice backend (or ``None``).
        _stt: Default speech-to-text provider (or ``None``).
        _tts: Default text-to-speech provider (or ``None``).
        _room_recorder_mgr: Manager for room-level media recording.

    Cross-mixin methods (provided by other mixins in the MRO):
        get_room: From :class:`RoomLifecycleMixin`.
        _wire_audio_recording: From :class:`RecordingMixin`.
        _wire_av_video_recording: From :class:`RecordingMixin`.
        _wire_backend_video_recording: From :class:`RecordingMixin`.
        _wire_video_recording: From :class:`RecordingMixin`.
        _make_audio_track: From :class:`RecordingMixin`.
        _make_video_track: From :class:`RecordingMixin`.
    """

    _store: ConversationStore
    _lock_manager: RoomLockManager
    _channels: dict[str, Channel]
    _voice: VoiceBackend | None
    _stt: STTProvider | None
    _tts: TTSProvider | None
    _room_recorder_mgr: RoomRecorderManager


class VoiceOpsMixin(HelpersMixin):
    """Voice and video session connect/disconnect operations.

    Host contract: :class:`VoiceOpsHost`.
    """

    _store: ConversationStore
    _lock_manager: RoomLockManager
    _channels: dict[str, Channel]
    _voice: VoiceBackend | None
    _stt: STTProvider | None
    _tts: TTSProvider | None
    _room_recorder_mgr: RoomRecorderManager

    # Cross-mixin methods — attribute annotations avoid MRO shadowing
    get_room: Any  # see VoiceOpsHost
    _wire_audio_recording: Any  # see VoiceOpsHost
    _wire_av_video_recording: Any  # see VoiceOpsHost
    _wire_backend_video_recording: Any  # see VoiceOpsHost
    _wire_video_recording: Any  # see VoiceOpsHost
    _make_audio_track: Any  # see VoiceOpsHost
    _make_video_track: Any  # see VoiceOpsHost

    # ------------------------------------------------------------------
    # join / leave — unified session lifecycle
    # ------------------------------------------------------------------

    async def join(
        self,
        room_id: str,
        channel_id: str,
        *,
        session: VoiceSession | VideoSession | None = None,
        participant_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        backend: VoiceBackend | None = None,
        connection: Any = None,
        organization_id: str | None = None,
    ) -> VoiceSession | VideoSession:
        """Join a participant to a room via a channel.

        **Pull model** (``session=None``): the framework creates a session
        via the channel's backend, binds it to the room, wires recording,
        and starts listening.  ``participant_id`` is auto-generated if
        omitted.

        **Push model** (``session=<externally created>``): the framework
        binds the existing session and wires recording.  Used by SIP
        ``on_call`` handlers.

        Args:
            room_id: The room to join.
            channel_id: The channel to join through.
            session: Externally-created session (push model).
                Omit for pull model.
            participant_id: Participant ID.  Auto-generated if omitted.
            metadata: Optional session metadata.
            backend: Override backend for cross-transport bridging.
                When bridging sessions from different transports
                (e.g. SIP + WebRTC), pass the session's own backend
                so the bridge sends audio through the correct transport.
            connection: Protocol-specific connection for realtime voice
                channels (e.g. WebSocket).  Required when joining a
                :class:`RealtimeVoiceChannel`. May be an awaitable resolving
                to that connection: provider setup then overlaps the wait,
                under the same cancellable join. Bound that wait at the call
                site (e.g. the dial timeout); no active session or started hook
                is exposed until both transport and provider are ready.
            organization_id: The organization the caller acts for (RFC §17.2).
                The room is read scoped to it before any session is created
                or bound: another organization's room is not found, and none
                of its recordings is told of the session. Left unset, the
                read is unscoped.

        Returns:
            The voice or video session (created or passed in).

        Raises:
            RoomNotFoundError: If the room does not exist, or is another
                organization's.
            ChannelNotRegisteredError: If the channel is not registered.
            ChannelNotFoundError: If the channel is not attached to the room.
            RuntimeError: If the voice or video channel's bridge already holds
                ``max_participants`` sessions in the room: the session is
                left unbound, and one the join made is disconnected.
        """
        await self.get_room(room_id, organization_id=organization_id)
        channel = self._channels.get(channel_id)
        if channel is None:
            raise ChannelNotRegisteredError(f"Channel {channel_id} not registered")

        binding = await self._store.get_binding(room_id, channel_id)
        if binding is None:
            raise ChannelNotFoundError(f"Channel {channel_id} not attached to room {room_id}")

        if isinstance(channel, VoiceChannel):
            return await self._join_voice(
                room_id,
                channel_id,
                channel,
                binding,
                session=session,  # ty: ignore[invalid-argument-type]
                participant_id=participant_id,
                metadata=metadata,
                backend=backend,
            )

        from roomkit.channels.realtime_voice import RealtimeVoiceChannel

        if isinstance(channel, RealtimeVoiceChannel):
            pid = participant_id or f"participant-{uuid4().hex[:8]}"
            return await channel.start_session(
                room_id,
                pid,
                connection,
                metadata=metadata,
            )

        if isinstance(channel, VideoChannel):
            return await self._join_video(
                room_id,
                channel_id,
                channel,
                binding,
                session=session,
                participant_id=participant_id,
                metadata=metadata,
            )

        raise ChannelNotRegisteredError(
            f"Channel {channel_id} ({type(channel).__name__}) does not support join()"
        )

    async def _join_voice(
        self,
        room_id: str,
        channel_id: str,
        channel: VoiceChannel,
        binding: ChannelBinding,
        *,
        session: VoiceSession | None = None,
        participant_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        backend: VoiceBackend | None = None,
    ) -> VoiceSession:
        """Join a voice session to a room (internal)."""
        created = session is None
        if created:
            create_backend = backend or channel._backend
            if create_backend is None:
                raise VoiceBackendNotConfiguredError("VoiceChannel has no backend configured")
            pid = participant_id or f"participant-{uuid4().hex[:8]}"
            session = await create_backend.connect(
                room_id,
                pid,
                channel_id,
                metadata=metadata,
            )

        if session is None:
            raise RuntimeError("Voice session was not created by the backend")

        try:
            # The kit announces the session below, once, before join() returns.
            channel._bind_for_kit(session, room_id, binding, backend=backend)
        except Exception:
            # A refused bind leaves nothing bound (a full bridge refuses first,
            # RFC §12.7.2); a session the kit made for this join is hung up,
            # not left open, and the refusal is what the caller gets.
            if created:
                try:
                    await create_backend.disconnect(session)
                except Exception:
                    logger.exception("Disconnecting refused voice session %s failed", session.id)
            raise
        await record_reached(
            self._store, self._lock_manager, room_id, session.participant_id, channel_id
        )
        # The session's own transport: one added with add_backend() serves it.
        backend_ref = channel._resolve_session_backend(session)
        self._wire_call_recording(room_id, channel_id, session, channel, backend_ref)

        # Pull model: start listening (push model backends stream already)
        if created and backend_ref is not None and hasattr(backend_ref, "start_listening"):
            await backend_ref.start_listening(session)  # ty: ignore[call-non-callable]

        await self._emit_framework_event(
            "voice_session_started",
            room_id=room_id,
            channel_id=channel_id,
            data={
                "session_id": session.id,
                "participant_id": session.participant_id,
                "channel_id": channel_id,
            },
        )
        return session

    def _wire_call_recording(
        self,
        room_id: str,
        channel_id: str,
        session: VoiceSession,
        channel: VoiceChannel,
        backend: VoiceBackend | None,
    ) -> None:
        """Have the recorders of *room_id* follow the call, unless it ended or
        went to another room while it was joining this one."""
        if (
            channel._bound_calls.get(session.id) is not session
            or channel.resolve_trace_room(session.id) != room_id
        ):
            return
        from roomkit.channels.av import AudioVideoChannel

        self._wire_audio_recording(room_id, channel_id, session, channel)
        if isinstance(channel, AudioVideoChannel):
            self._wire_av_video_recording(room_id, channel_id, session, channel)
        else:
            self._wire_call_video_recording(room_id, channel_id, session, channel, backend)

    def _wire_call_video_recording(
        self,
        room_id: str,
        channel_id: str,
        session: VoiceSession,
        channel: VoiceChannel,
        backend: VoiceBackend | None,
    ) -> None:
        """Record the video of a call a plain VoiceChannel carries, served by
        the ``video`` facet of the session's combined A/V backend (legacy)."""
        if not isinstance(backend, AudioVideoBackend):
            return
        if channel._recording is not None and not channel._recording.video:
            return
        self._wire_backend_video_recording(room_id, channel_id, session, backend.video, channel)

    async def _join_video(
        self,
        room_id: str,
        channel_id: str,
        channel: Any,
        binding: ChannelBinding,
        *,
        session: Any = None,
        participant_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> VideoSession:
        """Join a video session to a room (internal)."""
        created = session is None
        if created:
            pid = participant_id or f"participant-{uuid4().hex[:8]}"
            session = await channel.backend.connect(
                room_id,
                pid,
                channel_id,
                metadata=metadata,
            )
        try:
            if created and (session.room_id != room_id or session.channel_id != channel_id):
                raise ValueError("Video backend connected to a different channel or room")
            channel.bind_session(session, room_id, binding)
        except Exception:
            # Refused before it was bound (a full bridge, a refused
            # recording): a session this join made is hung up (RFC §12.8.9).
            if created:
                try:
                    await channel.backend.disconnect(session)
                except Exception:
                    logger.exception("Disconnecting refused video session %s failed", session.id)
            raise
        await record_reached(
            self._store, self._lock_manager, room_id, session.participant_id, channel_id
        )
        self._wire_video_recording(room_id, channel_id, session, channel)
        return session

    async def leave(self, session: VoiceSession | VideoSession) -> None:
        """Remove a participant from a room.

        Stops listening, unbinds the session, removes recording tracks,
        and disconnects the backend.

        Args:
            session: The session to leave.
        """
        if isinstance(session, VideoSession):
            await self._leave_video(session)
            return

        channel = self._channels.get(session.channel_id)
        if isinstance(channel, VoiceChannel):
            await self._leave_voice(session, channel)
            return

        from roomkit.channels.realtime_voice import RealtimeVoiceChannel

        if isinstance(channel, RealtimeVoiceChannel):
            await channel.end_session(session)
            return

        channel_type = type(channel).__name__ if channel is not None else "None"
        logger.warning(
            "leave() called for unhandled channel %r (%s) (session %s)",
            session.channel_id,
            channel_type,
            session.id,
        )

    async def _leave_voice(self, session: VoiceSession, channel: VoiceChannel) -> None:
        """Leave a voice session (internal)."""
        if channel._bound_calls.get(session.id, session) is not session:
            return

        # The session's own transport (one added with add_backend() serves
        # its sessions), and the room the call is in, which may not be the one
        # it was opened for: resolved before unbinding forgets them.
        backend = channel._resolve_session_backend(session)
        room_id = channel.resolve_trace_room(session.id) or session.room_id
        # The kit announces the end below, once the transport let the session
        # go; a session the transport already unbound was announced then.
        was_bound = channel._unbind_for_kit(session)

        if backend:
            if hasattr(backend, "stop_listening"):
                await backend.stop_listening(session)  # ty: ignore[call-non-callable]
            await backend.disconnect(session)

        if not was_bound:
            return
        await self._emit_framework_event(
            "voice_session_ended",
            room_id=room_id,
            channel_id=session.channel_id,
            data=session_ended_data(session, session.channel_id),
        )

    async def _leave_video(self, session: VideoSession) -> None:
        """Release a call's audio binding after its video facet hangs up."""
        # A call track names its voice channel. Only the channel holding the
        # exact video session may release it, even after id reuse (§12.8.3).
        for channel in self._channels.values():
            if isinstance(channel, VideoChannel) and channel._owns_session(session):
                break
        else:
            return
        backend = channel.backend
        call = backend._call_for_video(session) if isinstance(backend, CallVideoBackend) else None
        await channel.disconnect_session(session, session.room_id)
        if call is not None:
            voice = self._channels.get(call.channel_id)
            if isinstance(voice, VoiceChannel) and voice._bound_calls.get(call.id) is call:
                voice.unbind_session(call)

    # ------------------------------------------------------------------
    # Deprecated methods — delegate to join/leave
    # ------------------------------------------------------------------

    async def connect_voice(
        self,
        room_id: str,
        participant_id: str,
        channel_id: str,
        *,
        metadata: dict[str, Any] | None = None,
        auto_greet: bool = False,
    ) -> VoiceSession:
        """Connect a participant to a voice session.

        .. deprecated::
            Use :meth:`join` instead::

                session = await kit.join(room_id, channel_id,
                                         participant_id=participant_id)
        """
        warnings.warn(
            "connect_voice() is deprecated. Use kit.join() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if auto_greet:
            warnings.warn(
                "connect_voice(auto_greet=True) is deprecated. "
                "Set auto_greet=True on the Agent instead.",
                DeprecationWarning,
                stacklevel=2,
            )
        return await self.join(  # ty: ignore[invalid-return-type]
            room_id,
            channel_id,
            participant_id=participant_id,
            metadata=metadata,
        )

    async def disconnect_voice(self, session: VoiceSession) -> None:
        """Disconnect a voice session.

        .. deprecated::
            Use :meth:`leave` instead::

                await kit.leave(session)
        """
        warnings.warn(
            "disconnect_voice() is deprecated. Use kit.leave() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        await self.leave(session)

    async def bind_voice_session(
        self,
        session: VoiceSession,
        room_id: str,
        channel_id: str,
    ) -> None:
        """Bind an externally-created voice session (push model).

        .. deprecated::
            Use :meth:`join` instead::

                await kit.join(room_id, channel_id, session=session)
        """
        warnings.warn(
            "bind_voice_session() is deprecated. Use kit.join() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        await self.join(room_id, channel_id, session=session)

    async def transcribe(self, audio: AudioContent) -> TranscriptionResult:
        """Transcribe audio to text using configured STT provider.

        Args:
            audio: AudioContent with URL to audio file.

        Returns:
            TranscriptionResult with text and metadata.

        Raises:
            VoiceNotConfiguredError: If no STT provider is configured.
        """
        if self._stt is None:
            raise VoiceNotConfiguredError("No STT provider configured")
        return await self._stt.transcribe(audio)

    async def synthesize(self, text: str, *, voice: str | None = None) -> AudioContent:
        """Synthesize text to audio using configured TTS provider.

        Args:
            text: Text to synthesize.
            voice: Optional voice ID (uses provider default if not specified).

        Returns:
            AudioContent with URL to generated audio.

        Raises:
            VoiceNotConfiguredError: If no TTS provider is configured.
        """
        if self._tts is None:
            raise VoiceNotConfiguredError("No TTS provider configured")
        return await self._tts.synthesize(text, voice=voice)
