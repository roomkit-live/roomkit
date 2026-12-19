"""Combined audio/video backends: a voice backend whose calls may carry video.

A transport that carries a call's audio and video together (SIP with an
``m=video`` line, RTP with a parallel video stream, WebRTC with both tracks)
is one call. Its lifecycle is the voice backend's: ``on_session_ready`` when a
call's audio path is live, ``on_client_disconnected`` when the call ends. The
video of its calls is served by the ``video`` facet, a :class:`VideoBackend`
whose sessions carry the call's session id (RFC §12.8.3).

One object does not implement both :class:`VoiceBackend` and
:class:`VideoBackend`: their lifecycle methods share names and differ in
meaning, so a channel registering its voice callbacks would be served the
video ones.
"""

from __future__ import annotations

import logging
from abc import abstractmethod
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING
from weakref import ReferenceType, ref

from roomkit.video.backends.base import VideoBackend
from roomkit.video.base import (
    VideoChunk,
    VideoDisconnectCallback,
    VideoReceivedCallback,
    VideoSession,
    VideoSessionReadyCallback,
    VideoSessionState,
)
from roomkit.voice.backends.base import VoiceBackend

if TYPE_CHECKING:
    from roomkit.video.video_frame import VideoFrame
    from roomkit.voice.base import VoiceSession

logger = logging.getLogger("roomkit.video.av")

__all__ = ["AudioVideoBackend", "CallVideoBackend"]


class AudioVideoBackend(VoiceBackend):
    """A voice backend whose calls may carry video.

    The call is the :class:`~roomkit.voice.base.VoiceSession`: the backend's
    own ``on_session_ready`` and ``on_client_disconnected`` report every call,
    with or without video. :attr:`video` serves the video of the calls that
    negotiated it, under the call's session id::

        backend.on_session_ready(on_call_ready)          # every call
        backend.video.on_session_ready(on_video_ready)   # calls with video
        backend.video.on_video_received(on_frame)
        VideoChannel("cam", backend=backend.video)
    """

    @property
    @abstractmethod
    def video(self) -> VideoBackend:
        """The video of this backend's calls (same session ids)."""
        ...


class CallVideoBackend(VideoBackend):
    """The video of an :class:`AudioVideoBackend`'s calls.

    Its sessions carry their call's id and live as long as their call: the
    owner registers one when its call negotiates video and ends it when the
    call ends. It creates no session of its own, and :meth:`disconnect` ends
    the call. Subclasses send video over their transport.
    """

    def __init__(self, owner: AudioVideoBackend) -> None:
        self._owner = owner
        self._sessions: dict[str, VideoSession] = {}
        self._calls: dict[str, ReferenceType[VoiceSession] | None] = {}
        self._received_callback: VideoReceivedCallback | None = None
        self._taps: list[VideoReceivedCallback] = []
        self._ready_callbacks: list[VideoSessionReadyCallback] = []
        self._ended_callbacks: list[VideoDisconnectCallback] = []

    @property
    def name(self) -> str:
        return f"{self._owner.name} video"

    # -- What the owner reports ------------------------------------------------

    def _add(self, session: VideoSession) -> None:
        """Hold the video session of a call, not yet reported live."""
        # The owner may reuse an id for an audio-only call before a late
        # disconnect. Keep the original identity without prolonging its life.
        call = self._owner.get_session(session.id)
        # None means the transport has no lookup yet. A dead weak reference
        # means a retired call and must never be rebound by ID.
        self._calls[session.id] = ref(call) if call is not None else None
        self._sessions[session.id] = session

    def _ready(self, session_id: str) -> None:
        """Report the call's video path live."""
        session = self._sessions.get(session_id)
        if session is None:
            return
        for cb in list(self._ready_callbacks):
            try:
                cb(session)
            except Exception:
                logger.exception("Video session ready callback failed: %s", session_id[:8])

    def _started(self, session: VideoSession) -> None:
        """Hold the video session of a call and report it live."""
        self._add(session)
        self._ready(session.id)

    def _ended(self, session_id: str) -> VideoSession | None:
        """End the video of a call that ended, and report it."""
        self._calls.pop(session_id, None)
        session = self._sessions.pop(session_id, None)
        if session is None:
            return None
        session.state = VideoSessionState.ENDED
        for cb in list(self._ended_callbacks):
            try:
                cb(session)
            except Exception:
                logger.exception("Video session ended callback failed: %s", session_id[:8])
        return session

    def _forget(self) -> None:
        """Drop what is left once the owner closed: its calls, ended first,
        reported their video ended."""
        self._calls.clear()
        self._sessions.clear()

    def _has_consumers(self) -> bool:
        return self._received_callback is not None or bool(self._taps)

    def _deliver(self, session_id: str, frame: VideoFrame) -> None:
        """Hand an inbound frame of a call's video to its consumers."""
        session = self._sessions.get(session_id)
        if session is None:
            return
        if self._received_callback is not None:
            self._received_callback(session, frame)
        for tap in self._taps:
            tap(session, frame)

    # -- VideoBackend ----------------------------------------------------------

    def _call_for_video(self, session: VideoSession) -> VoiceSession | None:
        if self.get_session(session.id) is not session:
            return None
        owner = self._calls.get(session.id)
        call = owner() if owner is not None else None
        if call is None or (
            type(self._owner).get_session is not VoiceBackend.get_session
            and self._owner.get_session(session.id) is not call
        ):
            return None
        return call

    def _owns_track(self, track: VideoSession, call: VoiceSession) -> bool:
        """Resolve a track once for transports with an optional voice registry."""
        if self.get_session(call.id) is not track:
            return False
        if self._calls.get(call.id) is None:
            current = self._owner.get_session(call.id)
            if current is not call and (current is not None or not _answered_as(track, call)):
                return False
            self._calls[call.id] = ref(call)
        return self._call_for_video(track) is call

    async def disconnect(self, session: VideoSession) -> None:
        """End the call this video belongs to."""
        call = self._call_for_video(session)
        if call is not None:
            await self._owner.disconnect(call)
            # Local hangup need not produce a remote disconnect callback.
            # The owner may have reused the id while disconnect was pending.
            if self.get_session(session.id) is session:
                self._ended(session.id)

    def get_session(self, session_id: str) -> VideoSession | None:
        return self._sessions.get(session_id)

    def list_sessions(self, room_id: str) -> list[VideoSession]:
        return [s for s in self._sessions.values() if s.room_id == room_id]

    def on_video_received(self, callback: VideoReceivedCallback) -> None:
        self._received_callback = callback

    def add_video_tap(self, callback: VideoReceivedCallback) -> None:
        self._taps.append(callback)

    def _remove_video_tap(self, callback: VideoReceivedCallback) -> None:
        self._taps.remove(callback)

    def on_session_ready(self, callback: VideoSessionReadyCallback) -> None:
        """Called with the video session when a call's video path is live."""
        self._ready_callbacks.append(callback)

    def on_client_disconnected(self, callback: VideoDisconnectCallback) -> None:
        """Called with the video session when its call ends."""
        self._ended_callbacks.append(callback)

    @abstractmethod
    async def send_video(
        self, session: VideoSession, video: bytes | AsyncIterator[VideoChunk]
    ) -> None: ...


def _answered_as(track: VideoSession, call: VoiceSession) -> bool:
    """Whether *track* was answered where *call* says it is. The host or the
    backend may change a call's room or channel once it is up, so this tells
    them apart only where no reference to the call was kept."""
    return (
        track.id == call.id
        and track.room_id == call.room_id
        and track.channel_id == call.channel_id
        and track.participant_id == call.participant_id
    )


def _is_video_of(backend: VideoBackend | None, track: VideoSession, call: VoiceSession) -> bool:
    """Whether *track* is the video of *call*, and not of another call of its
    id: a transport may reuse the id of a call that ended."""
    if isinstance(backend, CallVideoBackend):
        return backend._owns_track(track, call)
    held = backend.get_session(call.id) if backend is not None else None
    return (held is None or held is track) and _answered_as(track, call)


def _video_for_call(backend: VideoBackend | None, call: VoiceSession) -> VideoSession | None:
    """The video session of *call*; ``None`` for a call without video."""
    track = backend.get_session(call.id) if backend is not None else None
    return track if track is not None and _is_video_of(backend, track, call) else None
