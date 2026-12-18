"""Video channel for real-time video communication."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Coroutine
from typing import TYPE_CHECKING, Any, NamedTuple
from weakref import WeakValueDictionary

from roomkit import _clock
from roomkit.channels._video_hooks import VideoHooksMixin
from roomkit.channels._video_resources import _VideoResources
from roomkit.channels.base import Channel, FrameworkAwareChannel
from roomkit.core.task_utils import cancel_and_wait
from roomkit.models.channel import ChannelCapabilities
from roomkit.models.enums import (
    ChannelCategory,
    ChannelDirection,
    ChannelMediaType,
    ChannelType,
    HookTrigger,
)
from roomkit.video.bridge import VideoBridge, VideoBridgeConfig

if TYPE_CHECKING:
    from collections.abc import Callable

    from roomkit.core.framework import RoomKit
    from roomkit.models.channel import ChannelBinding, ChannelOutput
    from roomkit.models.context import RoomContext
    from roomkit.models.delivery import InboundMessage
    from roomkit.models.event import RoomEvent
    from roomkit.recorder.base import ChannelRecordingConfig
    from roomkit.video.backends.base import VideoBackend
    from roomkit.video.base import VideoSession
    from roomkit.video.bridge import BridgeVideoFrameFilter
    from roomkit.video.pipeline.config import VideoPipelineConfig
    from roomkit.video.recorder.base import (
        VideoRecorder,
        VideoRecordingConfig,
        VideoRecordingHandle,
    )
    from roomkit.video.video_frame import VideoFrame
    from roomkit.video.vision.base import VisionProvider, VisionResult

logger = logging.getLogger("roomkit.video")


class _RoomCapture(NamedTuple):
    session: VideoSession
    tap: Callable[[VideoSession, VideoFrame], None]
    release: Callable[[], None]


class VideoChannel(VideoHooksMixin, FrameworkAwareChannel, Channel):
    """Real-time video communication channel.

    Wires a :class:`VideoBackend` into the RoomKit framework,
    managing session lifecycle, hook triggers, and optional
    :class:`VisionProvider` for periodic frame analysis.
    """

    channel_type = ChannelType.VIDEO
    category = ChannelCategory.TRANSPORT
    direction = ChannelDirection.BIDIRECTIONAL

    def __init__(
        self,
        channel_id: str,
        *,
        backend: VideoBackend,
        vision: VisionProvider | None = None,
        vision_interval_ms: int = 2000,
        pipeline: VideoPipelineConfig | None = None,
        recording: ChannelRecordingConfig | None = None,
        bridge: bool | VideoBridgeConfig | None = None,
    ) -> None:
        super().__init__(channel_id)
        self._backend = backend
        self._vision = vision
        self._vision_interval_ms = vision_interval_ms
        self._pipeline = pipeline
        self._recording = recording

        # Create video pipeline engine if config has processing stages

        self._video_resources = _VideoResources(pipeline, vision)
        self._video_pipeline = self._video_resources.pipeline
        self._framework: RoomKit | None = None

        # Video bridge for session-to-session forwarding
        if bridge is True:
            self._bridge: VideoBridge | None = VideoBridge()
        elif isinstance(bridge, VideoBridgeConfig):
            self._bridge = VideoBridge(bridge)
        else:
            self._bridge = None

        # Resolve recorder from pipeline
        self._recorder: VideoRecorder | None = pipeline.recorder if pipeline else None
        self._recording_config: VideoRecordingConfig | None = (
            pipeline.recording_config if pipeline else None
        )

        # Map session_id -> (room_id, binding) for routing
        self._session_bindings: dict[str, tuple[str, ChannelBinding]] = {}
        # Track scheduled fire-and-forget tasks for clean shutdown
        self._scheduled_tasks: set[asyncio.Task[Any]] = set()
        # Last vision result per session
        self._last_vision_results: dict[str, VisionResult] = {}
        # Timestamp of last vision analysis per session
        self._last_vision_ts: dict[str, float] = {}
        self._room_vision: dict[str, tuple[float, str, VisionResult]] = {}
        self._vision_epochs: dict[str, object] = {}
        # Sessions where backend signalled ready before bind_session ran. Two
        # cameras sharing a transport ID can report readiness before binding.
        self._session_ready_pending: WeakValueDictionary[int, VideoSession] = WeakValueDictionary()
        # Transport IDs can be reused while callbacks from an old connection are pending.
        self._sessions: dict[str, VideoSession] = {}
        self._started_sessions: set[str] = set()
        self._reserved_ids: set[str] = set()
        self._room_recordings: dict[str, _RoomCapture] = {}
        # Cached event loop for cross-thread scheduling
        self._event_loop: asyncio.AbstractEventLoop | None = None
        # Active recording handles per session
        self._recording_handles: dict[str, VideoRecordingHandle] = {}
        self._failing_recordings: set[str] = set()  # handles whose last frame failed
        self._lifecycle = threading.Condition()
        self._active_callbacks: dict[str, int] = {}
        self._closing = False
        # Room-level media recording taps
        self._media_taps: list[Callable[[VideoSession, VideoFrame], None]] = []

        # Wire backend callbacks
        backend.on_video_received(self._on_video_received)
        backend.on_session_ready(self._on_session_ready)
        backend.on_client_disconnected(self._on_backend_disconnected)

    # -- Framework integration --

    def set_framework(self, framework: RoomKit) -> None:
        """Set the framework reference for hook firing and event routing.

        Called automatically when the channel is registered with RoomKit.
        """
        self._framework = framework

    @property
    def provider_name(self) -> str | None:
        return self._backend.name

    @property
    def info(self) -> dict[str, Any]:
        return {
            "backend": self._backend.name,
            "vision": self._vision.name if self._vision else None,
            "vision_interval_ms": self._vision_interval_ms,
        }

    def capabilities(self) -> ChannelCapabilities:
        return ChannelCapabilities(
            media_types=[ChannelMediaType.VIDEO],
            supports_video=True,
        )

    def resolve_trace_room(self, session_id: str | None) -> str | None:
        """Resolve room_id from video session bindings."""
        if session_id is None:
            return None
        binding_info = self._session_bindings.get(session_id)
        return binding_info[0] if binding_info else None

    def add_media_tap(self, callback: Callable[[VideoSession, VideoFrame], None]) -> None:
        """Register a tap that receives every video frame (for room recording)."""
        self._media_taps.append(callback)

    # -------------------------------------------------------------------------
    # Task scheduling
    def _schedule(
        self, coro: Coroutine[Any, Any, Any], *, name: str, kit_work: bool = False
    ) -> None:
        """Schedule *coro* as a fire-and-forget task.

        Works from both the event-loop thread and foreign threads
        (e.g. backend capture callbacks dispatched via call_soon_threadsafe).
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # Foreign thread — dispatch via cached event loop
            cached = self._event_loop
            if cached is not None and cached.is_running():
                cached.call_soon_threadsafe(self._create_task, coro, name, kit_work)
            else:
                coro.close()
            return
        self._event_loop = loop
        self._create_task(coro, name, kit_work)

    def _create_task(
        self, coro: Coroutine[Any, Any, Any], name: str, kit_work: bool = False
    ) -> None:
        """Create and track an asyncio task (must run on the event loop
        thread). *kit_work* (a session's framework event, its hook) is held
        by the kit too: its close gives it the grace, then cuts it (RFC
        §12.10.4)."""
        task = asyncio.get_running_loop().create_task(coro, name=name)
        task.add_done_callback(self._task_done)
        self._scheduled_tasks.add(task)
        if kit_work and self._framework is not None:
            self._framework._hold_channel_work(task)

    def _task_done(self, task: asyncio.Task[Any]) -> None:
        self._scheduled_tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error(
                "Unhandled exception in scheduled task %s: %s",
                task.get_name(),
                exc,
                exc_info=exc,
            )

    # -------------------------------------------------------------------------
    # Session lifecycle
    def bind_session(
        self,
        session: VideoSession,
        room_id: str,
        binding: ChannelBinding,
    ) -> None:
        """Bind a video session to a room for event routing.

        The session is admitted first: a bridge with no room left for it, or
        a recorder that refuses its recording (a ``storage`` with '..', a
        directory it cannot create), refuses it before anything is bound to
        the room (RFC §12.8.9, §12.8.10).
        """
        # The binding decides, not the session's own fields: a call's video,
        # served by a combined backend's facet, carries its call's channel
        # and room (RFC §12.8.3).
        if binding.room_id != room_id or binding.channel_id != self.channel_id:
            raise ValueError("Video binding does not match this channel and room")
        self._admit(session, room_id, binding)
        if self._bridge is not None:
            self._bridge._activate(session, room_id)
        # Emit framework event
        if self._framework:
            self._schedule(
                self._emit_session_event("video_session_started", session, room_id),
                name=f"video_session_started:{session.id}",
                kit_work=True,
            )
        with self._lifecycle:
            pending = self._session_ready_pending.pop(id(session), None)
        if pending is session:
            self._on_session_ready(session)

    def _admit(self, session: VideoSession, room_id: str, binding: ChannelBinding) -> None:
        """Register *session* with the bridge and start its recording, or
        refuse it with neither: the bridge raises when it holds
        ``max_participants`` sessions of the room, the recorder when it refuses."""
        with self._lifecycle:
            if self._closing:
                raise RuntimeError("Video channel closed")
            if session.id in self._sessions or session.id in self._reserved_ids:
                raise ValueError("Video session already bound")
            self._reserved_ids.add(session.id)
            self._sessions[session.id] = session
        bridge, bridged = self._bridge, False
        try:
            if bridge is not None:
                bridge._reserve(session, room_id, self._backend)
                bridged = True
            self._start_recording(session)
            with self._lifecycle:
                if not self._closing and self._owns_session(session):
                    self._session_bindings[session.id] = (room_id, binding)
                    self._free_id(session.id)
                    return
            self._stop_recording(session.id)
            raise RuntimeError("Video session ended during admission")
        except Exception:
            if bridge is not None and bridged:
                bridge.remove_session(session.id)
            with self._lifecycle:
                self._sessions.pop(session.id, None)
                self._free_id(session.id)
            raise

    def _free_id(self, session_id: str) -> None:
        self._reserved_ids.discard(session_id)
        self._lifecycle.notify_all()

    def _attach_room_recording(
        self,
        session: VideoSession,
        tap: Callable[[VideoSession, VideoFrame], None],
        release: Callable[[], None],
    ) -> None:
        if self._owns_session(session):
            self._room_recordings[session.id] = _RoomCapture(session, tap, release)
        else:
            release()

    def _detach_room_recording(self, session_id: str) -> None:
        recording = self._room_recordings.pop(session_id, None)
        if recording is not None:
            try:
                recording.release()
            except Exception:
                logger.exception("Failed to remove a room video track")

    def _owns_session(self, session: VideoSession) -> bool:
        return self._sessions.get(session.id) is session

    def unbind_session(self, session: VideoSession) -> None:
        """Remove session binding and clean up state."""
        with self._lifecycle:
            self._session_ready_pending.pop(id(session), None)
            if self._closing or not self._owns_session(session):
                return
            self._started_sessions.discard(session.id)
            del self._sessions[session.id]
            if session.id not in self._session_bindings:
                # A pending admission rolls back its own bridge slot and recording.
                return
            self._reserved_ids.add(session.id)
            # Detach immediately even if a recorder disconnects in tap_frame.
            # Both operations must finish before stop or reuse of the ID.
            self._active_callbacks[session.id] = self._active_callbacks.get(session.id, 0) + 1
        try:
            if self._bridge is not None:
                self._bridge.remove_session(session.id)
            self._detach_room_recording(session.id)
        finally:
            self._finish_callback(session)

    def _finish_release(self, session: VideoSession) -> None:
        try:
            self._release_session(session)
        finally:
            with self._lifecycle:
                self._free_id(session.id)

    def _release_session(self, session: VideoSession) -> None:
        # A recording that fails to stop is logged: the session leaves all the same.
        self._stop_recording(session.id)
        binding_info = self._session_bindings.pop(session.id, None)
        if self._video_pipeline is not None:
            self._video_pipeline.reset(session.id)
        self._last_vision_results.pop(session.id, None)
        self._forget_session_vision(session.id)
        self._last_vision_ts.pop(session.id, None)
        if binding_info and self._framework:
            room_id = binding_info[0]
            self._schedule(
                self._emit_session_event("video_session_ended", session, room_id),
                name=f"video_session_ended:{session.id}",
                kit_work=True,
            )
            self._schedule(
                self._fire_session_hook(HookTrigger.ON_VIDEO_SESSION_ENDED, session, room_id),
                name=f"video_session_ended_hook:{session.id}",
                kit_work=True,
            )

    async def connect_session(
        self,
        session: Any,
        room_id: str,
        binding: ChannelBinding,
    ) -> None:
        """Accept a video session via process_inbound."""
        self.bind_session(session, room_id, binding)

    async def disconnect_session(self, session: Any, room_id: str) -> None:
        """Clean up a video session on remote disconnect."""
        if self._owns_session(session):
            self.unbind_session(session)
            await self._backend.disconnect(session)

    def update_binding(self, room_id: str, binding: ChannelBinding) -> None:
        """Update cached bindings for all sessions in a room."""
        for sid, (rid, _old) in self._session_bindings.items():
            if rid == room_id:
                self._session_bindings[sid] = (rid, binding)

    # -------------------------------------------------------------------------
    # Backend callbacks
    def _on_video_received(self, session: VideoSession, frame: VideoFrame) -> None:
        """Handle a video frame from the backend.

        If a pipeline is configured, the frame goes through decode → resize
        before reaching taps and vision.  Otherwise it's passed as-is.
        """
        if self._closing or self._video_resources.closed or not self._owns_session(session):
            return
        binding_info = self._session_bindings.get(session.id)
        if binding_info is None:
            return

        # Run pipeline stages (decoder, resizer) if configured
        if self._video_pipeline is not None:
            processed = self._video_pipeline.process_inbound(session.id, frame)
            if processed is None or not self._owns_session(session):
                return  # dropped frame or disconnected source (e.g., decoder needs keyframe)
            frame = processed

            # Drain filter events and fire detection hooks
            for fe in self._video_pipeline.drain_events(session.id):
                if fe.data is None:
                    continue
                fe.data.session = session
                self._schedule(
                    self._fire_video_detection_hook(session, fe.data, binding_info[0]),
                    name=f"detection:{session.id}",
                )

        # Recorder tap runs on every frame
        self._record_frame(session, frame)
        if not self._owns_session(session):
            return
        # A room track belongs to this connection even when another room reuses its ID.
        recording = self._room_recordings.get(session.id)
        if recording is not None and recording.session is session:
            recording.tap(session, frame)
        for tap in self._media_taps:
            tap(session, frame)

        if not self._owns_session(session):
            return
        # Forward to other sessions via bridge
        if self._bridge is not None:
            if self._framework is None or not self._framework.hook_engine.has_hooks(
                HookTrigger.BEFORE_BRIDGE_VIDEO
            ):
                self._bridge.forward(session, frame)
            else:
                self._schedule(
                    self._fire_bridge_video_and_forward(session, frame),
                    name=f"bridge_video:{session.id}",
                )

        # A synchronous bridge filter may have replaced this connection.
        if not self._owns_session(session):
            return
        # Vision: pipeline config > direct channel param
        vision = None
        if self._pipeline is not None and self._pipeline.vision is not None:
            vision = self._pipeline.vision
        if vision is None:
            vision = self._vision
        if vision is None:
            return
        # Throttle before creating a task — avoids O(fps) task allocation
        if frame.timestamp_ms is not None:
            now_ms = frame.timestamp_ms
        else:
            now_ms = _clock.monotonic() * 1000.0
        last_ts = self._last_vision_ts.get(session.id, -float("inf"))
        if now_ms - last_ts < self._vision_interval_ms:
            return
        # Set to current time now to prevent overlapping tasks.
        # _analyze_frame updates this again on completion so the next
        # interval starts AFTER the API call finishes.
        self._last_vision_ts[session.id] = now_ms
        self._schedule(
            self._analyze_bound_frame(session, frame, binding_info[0]),
            name=f"vision:{session.id}",
        )

    async def _analyze_bound_frame(
        self, session: VideoSession, frame: VideoFrame, room_id: str
    ) -> None:
        if self._owns_session(session):
            await self._analyze_frame(session, frame, room_id)

    def _on_session_ready(self, session: VideoSession) -> None:
        """Backend signals the video path is live."""
        with self._lifecycle:
            if self._closing or self._video_resources.closed:
                return
            binding_info = self._session_bindings.get(session.id)
            if binding_info is None or not self._owns_session(session):
                # A replacement can be live before its predecessor's disconnect arrives.
                self._session_ready_pending[id(session)] = session
                return
            # Binding and a transport callback can both observe readiness.
            if session.id in self._started_sessions:
                return
            self._started_sessions.add(session.id)
            room_id = binding_info[0]
        if self._framework:
            self._schedule(
                self._fire_session_hook(HookTrigger.ON_VIDEO_SESSION_STARTED, session, room_id),
                name=f"video_session_hook:{session.id}",
                kit_work=True,
            )

    def _on_backend_disconnected(self, session: VideoSession) -> None:
        """Backend signals the client disconnected."""
        self.unbind_session(session)

    # -------------------------------------------------------------------------
    # Bridge helpers

    async def _fire_bridge_video_and_forward(
        self, session: VideoSession, frame: VideoFrame
    ) -> None:
        """Fire BEFORE_BRIDGE_VIDEO hook, then forward via bridge.

        Called on the event loop when BEFORE_BRIDGE_VIDEO hooks are
        registered.  The hook can block the frame (``HookResult.block()``)
        or modify it (``HookResult.modify(event=...)``).
        """
        if self._bridge is None or self._framework is None or not self._owns_session(session):
            return
        room_id = self._session_bindings.get(session.id, (None, None))[0]
        if room_id is None:
            return
        try:
            from roomkit.video.events import BridgeVideoEvent

            context = await self._framework._build_context(room_id)
            event = BridgeVideoEvent(session=session, frame=frame, room_id=room_id)
            result = await self._framework.hook_engine.run_sync_hooks(
                room_id,
                HookTrigger.BEFORE_BRIDGE_VIDEO,
                event,
                context,
                skip_event_filter=True,
            )
            if not result.allowed:
                return
            # A hook that returned a modified event forwards *its* frame
            # (RFC §12.8). ``set_bridge_filter`` stays the cheaper path for
            # per-frame work — audio-thread, no context build — but a hook
            # that does modify must not be silently ignored.
            if isinstance(result.event, BridgeVideoEvent):
                frame = result.event.frame
        except Exception:
            logger.exception("Error firing BEFORE_BRIDGE_VIDEO hook")
        if self._owns_session(session):
            self._bridge.forward(session, frame)

    def set_bridge_filter(self, fn: BridgeVideoFrameFilter | None) -> None:
        """Set a synchronous filter for bridged video frames.

        The filter runs as each frame is forwarded: in the video callback
        thread, or, once a ``BEFORE_BRIDGE_VIDEO`` hook is registered, after
        that hook in a task of its own (RFC §12.8.9).  It receives
        ``(source_session, frame)`` and returns the frame (possibly modified)
        or ``None`` to drop it.

        This is the synchronous equivalent of ``BEFORE_BRIDGE_VIDEO``
        — use it for fast operations like per-session muting.

        Args:
            fn: Filter function, or ``None`` to remove.
        """
        if self._bridge is not None:
            self._bridge.set_frame_filter(fn)

    # -- Channel ABC implementation --
    async def handle_inbound(self, message: InboundMessage, context: RoomContext) -> RoomEvent:
        from roomkit.models.event import EventSource
        from roomkit.models.event import RoomEvent as RoomEventModel

        return RoomEventModel(
            room_id=context.room.id,
            source=EventSource(
                channel_id=self.channel_id,
                channel_type=self.channel_type,
                participant_id=message.sender_id,
                external_id=message.external_id,
                provider=self.provider_name,
            ),
            content=message.content,
            idempotency_key=message.idempotency_key,
            metadata=message.metadata,
        )

    async def deliver(
        self, event: RoomEvent, binding: ChannelBinding, context: RoomContext
    ) -> ChannelOutput:
        from roomkit.models.channel import ChannelOutput as ChannelOutputModel

        # Video channel does not deliver text events — it handles
        # video frames via the backend, not the standard deliver path.
        # System events and internal-visibility events are skipped.
        return ChannelOutputModel.empty()

    async def close(self) -> None:
        with self._lifecycle:
            self._closing = True
            pending = bool(self._active_callbacks or self._reserved_ids)
        if pending:
            await asyncio.to_thread(self._wait_for_callbacks)
        # Cancel scheduled tasks
        # Cancelled and awaited, but the one running this close (a handler of
        # a session's end that closes the kit), which would wait for itself.
        await cancel_and_wait(*self._scheduled_tasks, log_errors_to=logger)
        self._scheduled_tasks.clear()
        for session_id in list(self._room_recordings):
            self._detach_room_recording(session_id)
        recording_error = self._stop_all_recordings()
        # Close video pipeline
        await self._video_resources.close()
        # Close video bridge
        if self._bridge is not None:
            self._bridge.close()
        # Close backend last
        await self._backend.close()
        self._sessions.clear()
        self._session_bindings.clear()
        self._last_vision_results.clear()
        self._last_vision_ts.clear()
        self._room_vision.clear()
        self._vision_epochs.clear()
        self._session_ready_pending.clear()
        self._started_sessions.clear()
        if recording_error is not None:
            raise recording_error

    # -------------------------------------------------------------------------
    # Session recording
    def _record_frame(self, session: VideoSession, frame: VideoFrame) -> None:
        """Hand one frame to the session's recording.

        A recorder that fails loses that frame alone: it goes on to the bridge
        and to vision. The failure is logged once until a frame is recorded again.
        """
        if self._recorder is None:
            return
        with self._lifecycle:
            handle = self._recording_handles.get(session.id)
            if self._closing or not self._owns_session(session) or handle is None:
                return
            self._active_callbacks[session.id] = self._active_callbacks.get(session.id, 0) + 1
        try:
            self._recorder.tap_frame(handle, frame)
            self._failing_recordings.discard(handle.id)
        except Exception:
            if handle.id not in self._failing_recordings:
                logger.exception("Recording %s failed on a frame", handle.id)
            self._failing_recordings.add(handle.id)
        finally:
            self._finish_callback(session)

    def _finish_callback(self, session: VideoSession) -> None:
        with self._lifecycle:
            self._active_callbacks[session.id] -= 1
            if self._active_callbacks[session.id]:
                return
            del self._active_callbacks[session.id]
            self._lifecycle.notify_all()
            if self._owns_session(session):
                return
        self._finish_release(session)

    def _wait_for_callbacks(self) -> None:
        with self._lifecycle:
            self._lifecycle.wait_for(lambda: not self._active_callbacks and not self._reserved_ids)

    def _start_recording(self, session: VideoSession) -> None:
        if not (self._recorder and self._recording_config):
            return
        handle = self._recorder.start(session, self._recording_config)
        self._recording_handles[session.id] = handle
        logger.info("Recording started: %s for session %s", handle.id, session.id[:8])

    def _stop_recording(self, session_id: str) -> Exception | None:
        """Stop a session's recording; return, after logging it, what it raised.

        The recorder stores the file as configured even when finishing it
        fails, so the caller only decides whether to report the failure.
        """
        handle = self._recording_handles.pop(session_id, None)
        if handle is None or self._recorder is None:
            return None
        self._failing_recordings.discard(handle.id)
        try:
            result = self._recorder.stop(handle)
        except Exception as exc:
            logger.exception("Recording %s failed to stop", handle.id)
            return exc
        logger.info(
            "Recording stopped: %s (%d frames, %.1fs)",
            result.id,
            result.frame_count,
            result.duration_seconds,
        )
        return None

    def _stop_all_recordings(self) -> Exception | None:
        """Stop every open recording, then close the recorder, whatever fails.

        One recording failing to stop must not leave the next ones, nor the
        recorder's own close, undone: they would stay in the clear. Returns
        the first failure, for ``close()`` to raise once the channel is closed.
        """
        if self._recorder is None:
            self._recording_handles.clear()
            return None
        errors = [self._stop_recording(session_id) for session_id in list(self._recording_handles)]
        try:
            self._recorder.close()
        except Exception as exc:
            logger.exception("Video recorder failed to close")
            errors.append(exc)
        return next((error for error in errors if error is not None), None)

    # -------------------------------------------------------------------------
    # Public helpers
    @property
    def backend(self) -> VideoBackend:
        """The video backend."""
        return self._backend

    @property
    def vision(self) -> VisionProvider | None:
        """The vision provider (if configured)."""
        return self._vision

    def get_last_vision_result(self, session_id: str) -> VisionResult | None:
        """Get the most recent vision analysis for a session."""
        return self._last_vision_results.get(session_id)
