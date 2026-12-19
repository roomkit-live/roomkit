"""Video bridge for direct session-to-session video forwarding."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from roomkit import _clock

if TYPE_CHECKING:
    from roomkit.video.backends.base import VideoBackend
    from roomkit.video.base import VideoSession
    from roomkit.video.video_frame import VideoFrame

logger = logging.getLogger("roomkit.video.bridge")

# Synchronous filter called before forwarding each frame.
# Returns the (possibly modified) frame, or None to drop it.
BridgeVideoFrameFilter = Callable[["VideoSession", "VideoFrame"], "VideoFrame | None"]

# Synchronous processor called for each (target_session, frame) pair.
# Returns a VideoFrame ready for send_video_sync.
BridgeVideoFrameProcessor = Callable[["VideoSession", "VideoFrame"], "VideoFrame"]


@dataclass
class VideoBridgeConfig:
    """Configuration for video bridging between video sessions.

    Args:
        enabled: Whether bridging is active.
        max_participants: Maximum sessions per room.
        forwarding_strategy: ``"forward"`` for direct frame forwarding.
            ``"composite"`` (grid layout) is deferred to a future release.
        keyframe_interval_s: Send PLI to each source every N seconds.
            Ensures decoder recovery after packet loss on the outbound
            bridge-to-receiver path. Set to ``0`` to disable.
        keyframe_wait_s: How long a target drops the delta frames of a source
            that has not delivered it a keyframe yet, timed from the first
            delta dropped (RFC §12.8.9).  A decoder fed
            deltas from a mid-stream point renders garbage until the next
            keyframe, so the bridge waits for one — but only this long: a
            source that never answers PLI (a B2BUA that does not relay RTCP
            feedback) would otherwise leave the target black forever, which is
            worse than a briefly corrupt picture.  ``add_session`` already
            requests a keyframe from every peer on join, so a cooperating
            source answers well inside the default.  Set to ``0`` to forward
            unconditionally.
    """

    enabled: bool = True
    max_participants: int = 10
    forwarding_strategy: Literal["forward"] = "forward"
    keyframe_interval_s: float = 5.0
    keyframe_wait_s: float = 1.0


@dataclass
class _BridgedVideoSession:
    """A session registered for video bridging."""

    session: VideoSession
    room_id: str
    backend: VideoBackend
    active: bool = False


class VideoBridge:
    """Forwards video frames between video sessions in the same room.

    For 2-party rooms, video from session A is sent directly to
    session B and vice versa.  N-party compositing (grid layout)
    is deferred — only ``"forward"`` mode is supported for now.

    All public methods are thread-safe — ``forward()`` is called
    from video callback threads.
    """

    def __init__(self, config: VideoBridgeConfig | None = None) -> None:
        self._config = config or VideoBridgeConfig()
        # room_id -> {session_id -> _BridgedVideoSession}
        self._rooms: dict[str, dict[str, _BridgedVideoSession]] = {}
        self._lock = threading.Lock()
        self._frame_filter: BridgeVideoFrameFilter | None = None
        self._frame_processor: BridgeVideoFrameProcessor | None = None
        # Track last PLI request time per source session
        self._last_pli_at: dict[str, float] = {}
        # Per-session frame counters for debug logging
        self._frame_counts: dict[str, int] = {}
        self._keyframe_counts: dict[str, int] = {}
        # Last keyframe per source session (for stats only)
        self._last_keyframes: dict[str, VideoFrame] = {}
        # Per-target: set of source IDs that have delivered a keyframe.
        # Delta frames are gated until a keyframe initializes the decoder.
        self._keyframe_delivered: dict[str, set[str]] = {}
        # (target_id, source_id) -> when that pair started holding deltas.
        # Bounds the gate: see VideoBridgeConfig.keyframe_wait_s.
        self._delta_hold_since: dict[tuple[str, str], float] = {}

    @property
    def config(self) -> VideoBridgeConfig:
        return self._config

    def set_frame_filter(self, fn: BridgeVideoFrameFilter | None) -> None:
        """Set a synchronous filter called before forwarding each frame.

        The filter receives ``(source_session, frame)`` and returns the
        frame (possibly modified) or ``None`` to drop it.  Runs where
        :meth:`forward` is called — the video callback thread, or a task on
        the event loop once a ``BEFORE_BRIDGE_VIDEO`` hook is registered —
        and must complete quickly.
        """
        self._frame_filter = fn

    def set_frame_processor(self, fn: BridgeVideoFrameProcessor | None) -> None:
        """Set a processor for outbound frames before sending.

        The processor receives ``(target_session, frame)`` and returns
        a ``VideoFrame`` ready for ``send_video_sync``.  Used for
        per-target transcoding or resolution adaptation.
        """
        self._frame_processor = fn

    def add_session(
        self,
        session: VideoSession,
        room_id: str,
        backend: VideoBackend,
    ) -> None:
        """Register a session for video bridging.

        Args:
            session: The video session to bridge.
            room_id: The room this session belongs to.
            backend: The backend used to send video to this session.

        Raises:
            RuntimeError: If the room has reached ``max_participants``.
        """
        self._reserve(session, room_id, backend)
        self._activate(session, room_id)

    def _reserve(self, session: VideoSession, room_id: str, backend: VideoBackend) -> None:
        """Hold capacity without exposing a pending recorder to live frames."""
        with self._lock:
            room = self._rooms.setdefault(room_id, {})
            if session.id not in room and len(room) >= self._config.max_participants:
                raise RuntimeError(
                    f"Room {room_id} has reached max bridge participants "
                    f"({self._config.max_participants})"
                )
            room[session.id] = _BridgedVideoSession(
                session=session,
                room_id=room_id,
                backend=backend,
            )
            logger.info(
                "VideoBridge: added session %s to room %s (%d participants)",
                session.id[:8],
                room_id,
                len(room),
            )

    def _activate(self, session: VideoSession, room_id: str) -> None:
        """Open the place held for *session*, which leaves the room it was in."""
        with self._lock:
            room = self._rooms.get(room_id, {})
            peer = room.get(session.id)
            if peer is None or peer.session is not session:
                return
            left = [other for other in self._rooms_of(session.id) if other != room_id]
            for other in left:
                self._leave_room(session.id, other)
            if left:
                self._forget_links(session.id)
            # New target starts with no keyframes delivered from any source
            self._keyframe_delivered[session.id] = set()
            existing = [bs for bs in room.values() if bs.active]
            peer.active = True

        # Request keyframes after admission. A backend may answer immediately.
        for bs in existing:
            logger.debug(
                "VideoBridge: requesting initial keyframe from %s for new participant %s",
                bs.session.id[:8],
                session.id[:8],
            )
            try:
                bs.backend.request_keyframe(bs.session)
            except Exception:
                logger.debug(
                    "Failed to request keyframe from %s", bs.session.id[:8], exc_info=True
                )

    def _cancel(self, session_id: str, room_id: str) -> None:
        """Give up the place held in *room_id*. A session that was to move
        there keeps the one it has."""
        with self._lock:
            if session_id in self._rooms.get(room_id, {}):
                self._leave_room(session_id, room_id)

    def remove_session(self, session_id: str) -> None:
        """Unregister a session from video bridging.

        Args:
            session_id: The session to remove.
        """
        with self._lock:
            rooms = self._rooms_of(session_id)
            if not rooms:
                return
            for room_id in rooms:
                self._leave_room(session_id, room_id)
            self._forget_links(session_id)
            logger.info(
                "VideoBridge: removed session %s from room %s (forwarded %d frames, %d keyframes)",
                session_id[:8],
                rooms[0],
                self._frame_counts.pop(session_id, 0),
                self._keyframe_counts.pop(session_id, 0),
            )

    def forward(self, session: VideoSession, frame: VideoFrame) -> None:
        """Forward a video frame from this session to others in the room.

        Sends the source frame directly to every other session.

        Args:
            session: The source session.
            frame: The video frame to forward.
        """
        if not self._config.enabled:
            return

        # Pre-forward filter (BEFORE_BRIDGE_VIDEO)
        if self._frame_filter is not None:
            filtered = self._frame_filter(session, frame)
            if filtered is None:
                return  # frame dropped
            frame = filtered

        # Periodic PLI: request keyframes from ALL sessions in the room.
        # Sending PLIs only to the active source is insufficient — other
        # sessions may be stuck in awaiting-keyframe mode (due to early
        # packet loss) and need a PLI to recover.  By sending PLIs to
        # every session, stuck senders receive a keyframe request and
        # resume frame delivery.
        if self._config.keyframe_interval_s > 0:
            now = _clock.monotonic()
            self._request_periodic_keyframes(session, now)

        with self._lock:
            room = self._active_room(session)
            if not room:
                return
            self._frame_counts[session.id] = self._frame_counts.get(session.id, 0) + 1
            if frame.keyframe:
                self._keyframe_counts[session.id] = self._keyframe_counts.get(session.id, 0) + 1
                self._last_keyframes[session.id] = frame
            targets = [bs for sid, bs in room.items() if sid != session.id and bs.active]

        if not targets:
            return

        for target in targets:
            self._send_to_target(session, target, frame)

    def get_participant_count(self, room_id: str) -> int:
        """Return the number of bridged sessions in a room."""
        with self._lock:
            room = self._rooms.get(room_id)
            return sum(bs.active for bs in room.values()) if room else 0

    def get_bridged_sessions(self, room_id: str) -> list[tuple[VideoSession, VideoBackend]]:
        """Return ``(session, backend)`` pairs for all sessions in a room."""
        with self._lock:
            room = self._rooms.get(room_id)
            if not room:
                return []
            return [(bs.session, bs.backend) for bs in room.values() if bs.active]

    def close(self) -> None:
        """Remove all sessions and clean up."""
        with self._lock:
            self._rooms.clear()
            self._last_pli_at.clear()
            self._frame_counts.clear()
            self._keyframe_counts.clear()
            self._last_keyframes.clear()
            self._keyframe_delivered.clear()
            self._delta_hold_since.clear()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _rooms_of(self, session_id: str) -> list[str]:
        """The rooms holding a place for a session: two while it moves. Caller holds the lock."""
        return [room_id for room_id, room in self._rooms.items() if session_id in room]

    def _leave_room(self, session_id: str, room_id: str) -> None:
        """Free a session's place in a room. Caller holds the lock."""
        del self._rooms[room_id][session_id]
        if not self._rooms[room_id]:
            del self._rooms[room_id]

    def _forget_links(self, session_id: str) -> None:
        """Drop the keyframes exchanged with the peers of a room, either way,
        and when one was last requested. Caller holds the lock."""
        self._last_pli_at.pop(session_id, None)
        self._last_keyframes.pop(session_id, None)
        self._keyframe_delivered.pop(session_id, None)
        # Remove this session from other targets' delivered sets
        for delivered in self._keyframe_delivered.values():
            delivered.discard(session_id)
        # Drop the hold timers this session appears in, either side
        for pair in [p for p in self._delta_hold_since if session_id in p]:
            del self._delta_hold_since[pair]

    def _request_periodic_keyframes(self, source: VideoSession, now: float) -> None:
        """Request keyframes from all sessions in the source's room if due.

        Unlike requesting only from the active source, this ensures that
        sessions stuck in awaiting-keyframe mode (due to packet loss)
        also receive PLI requests and can resume frame delivery.
        """
        sessions_to_pli: list[_BridgedVideoSession] = []
        with self._lock:
            for sid, bs in self._active_room(source).items():
                if not bs.active:
                    continue
                last_pli = self._last_pli_at.get(sid, 0.0)
                if now - last_pli >= self._config.keyframe_interval_s:
                    self._last_pli_at[sid] = now
                    sessions_to_pli.append(bs)
        for bs in sessions_to_pli:
            try:
                bs.backend.request_keyframe(bs.session)
                logger.debug("VideoBridge: PLI sent to %s (periodic)", bs.session.id[:8])
            except Exception:
                logger.debug(
                    "VideoBridge: PLI failed for %s",
                    bs.session.id[:8],
                    exc_info=True,
                )

    def _request_keyframe_for(self, session_id: str) -> None:
        """Request a keyframe from a specific session's backend."""
        with self._lock:
            for room in self._rooms.values():
                bs = room.get(session_id)
                if bs is not None:
                    break
            else:
                return
        try:
            bs.backend.request_keyframe(bs.session)
            logger.debug("VideoBridge: PLI sent to %s", session_id[:8])
        except Exception:
            logger.debug("VideoBridge: PLI failed for %s", session_id[:8], exc_info=True)

    def _active_room(self, source: VideoSession) -> dict[str, _BridgedVideoSession]:
        """Check ownership after callbacks that can replace a source. Caller holds the lock."""
        for room in self._rooms.values():
            peer = room.get(source.id)
            if peer is not None and peer.active and peer.session is source:
                return room
        return {}

    def _may_forward(self, source_id: str, target_id: str, frame: VideoFrame) -> bool:
        """Whether *target* may receive this frame from *source* yet (RFC §12.8).

        A target's decoder needs a keyframe before deltas mean anything, so the
        first deltas of a pair are held until one arrives — but for at most
        ``keyframe_wait_s``.  Past that the source is presumed unable to answer
        PLI, and forwarding a corrupt picture beats forwarding nothing.
        """
        if self._config.keyframe_wait_s <= 0:
            return True

        pair = (target_id, source_id)
        now = _clock.monotonic()
        with self._lock:
            delivered = self._keyframe_delivered.setdefault(target_id, set())
            if frame.keyframe:
                delivered.add(source_id)
                self._delta_hold_since.pop(pair, None)
                return True
            if source_id in delivered:
                return True
            waited = now - self._delta_hold_since.setdefault(pair, now)
            if waited < self._config.keyframe_wait_s:
                return False
            # Give up on the gate for this pair, and warn exactly once —
            # marking it delivered is what keeps the next delta from re-timing.
            delivered.add(source_id)

        logger.warning(
            "VideoBridge: no keyframe from %s for %s after %.1fs — forwarding "
            "delta frames anyway (source may not answer PLI)",
            source_id[:8],
            target_id[:8],
            self._config.keyframe_wait_s,
        )
        return True

    def _send_to_target(
        self,
        source: VideoSession,
        target: _BridgedVideoSession,
        frame: VideoFrame,
    ) -> None:
        if not self._may_forward(source.id, target.session.id, frame):
            return
        try:
            if self._frame_processor is not None:
                frame = self._frame_processor(target.session, frame)
            target.backend.send_video_sync(target.session, frame)
        except Exception:
            logger.exception(
                "VideoBridge: failed to forward video from %s to %s",
                source.id[:8],
                target.session.id[:8],
            )
