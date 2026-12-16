"""Local video backend using system webcam via OpenCV.

Requires ``opencv-python-headless``::

    pip install roomkit[local-video]
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from roomkit.core.task_utils import (
    awaited_by_the_current_task,
    spared_by_close,
    wait_for_unspared,
)
from roomkit.video.backends.base import VideoBackend
from roomkit.video.base import (
    VideoCapability,
    VideoChunk,
    VideoDisconnectCallback,
    VideoReceivedCallback,
    VideoSession,
    VideoSessionReadyCallback,
    VideoSessionState,
)
from roomkit.video.video_frame import VideoFrame

if TYPE_CHECKING:
    import cv2 as _cv2_type

logger = logging.getLogger("roomkit.video.local")


def _import_cv2() -> Any:
    """Import OpenCV, raising a clear error if missing."""
    try:
        import cv2

        return cv2
    except ImportError as exc:
        raise ImportError(
            "opencv-python-headless is required for LocalVideoBackend. "
            "Install it with: pip install roomkit[local-video]"
        ) from exc


@dataclass
class _Capture:
    """One clock per session, with at most one camera reader at a time."""

    started: float = field(default_factory=time.monotonic)
    sequence: int = 0
    thread: threading.Thread | None = None
    stop: threading.Event = field(default_factory=threading.Event)
    release_error: Exception | None = None


class LocalVideoBackend(VideoBackend):
    """Local webcam video backend using OpenCV.

    Captures frames from a local camera and fires
    ``on_video_received`` callbacks with raw RGB frames. A failed read
    ends the session and fires ``on_client_disconnected`` once. An explicit
    stop keeps the session available to resume.
    """

    def __init__(
        self,
        *,
        device: int = 0,
        fps: int = 30,
        width: int = 640,
        height: int = 480,
    ) -> None:
        self._cv2 = _import_cv2()
        self._device = device
        self._fps = fps
        self._width = width
        self._height = height

        self._closing = 0
        self._drain = asyncio.Lock()
        self._sessions: dict[str, VideoSession] = {}
        self._captures: dict[str, _Capture] = {}
        self._notifications: set[asyncio.Task[None]] = set()

        self._video_received_callbacks: list[VideoReceivedCallback] = []
        self._session_ready_callbacks: list[VideoSessionReadyCallback] = []
        self._disconnect_callbacks: list[VideoDisconnectCallback] = []

    @property
    def name(self) -> str:
        return "LocalVideoBackend"

    @property
    def capabilities(self) -> VideoCapability:
        return VideoCapability.NONE

    # -------------------------------------------------------------------------
    # Session lifecycle
    # -------------------------------------------------------------------------

    async def connect(
        self,
        room_id: str,
        participant_id: str,
        channel_id: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> VideoSession:
        if self._closing:
            raise RuntimeError("Camera backend is closing")
        session_id = uuid4().hex
        session_meta = {
            "device": self._device,
            "fps": self._fps,
            "width": self._width,
            "height": self._height,
            "backend": self.name,
            **(metadata or {}),
        }
        session = VideoSession(
            id=session_id,
            room_id=room_id,
            participant_id=participant_id,
            channel_id=channel_id,
            state=VideoSessionState.ACTIVE,
            metadata=session_meta,
        )
        self._sessions[session_id] = session
        self._captures[session_id] = _Capture()
        logger.info(
            "Video session %s created (device=%d, %dx%d@%dfps)",
            session_id[:8],
            self._device,
            self._width,
            self._height,
            self._fps,
        )
        return session

    async def disconnect(self, session: VideoSession) -> None:
        if self._sessions.get(session.id) is not session:
            return
        session.state = VideoSessionState.ENDED
        await self.stop_capture(session)
        self._captures.pop(session.id, None)
        logger.info("Video session %s disconnected", session.id[:8])

    async def send_video(
        self,
        session: VideoSession,
        video: bytes | AsyncIterator[VideoChunk],
    ) -> None:
        # Local backend does not support outbound video display (headless).
        # A future version could show frames via cv2.imshow().
        logger.debug("send_video called on LocalVideoBackend (no-op)")

    def get_session(self, session_id: str) -> VideoSession | None:
        return self._sessions.get(session_id)

    def list_sessions(self, room_id: str) -> list[VideoSession]:
        return [
            s
            for s in self._sessions.values()
            if s.room_id == room_id and s.state != VideoSessionState.ENDED
        ]

    async def close(self) -> None:
        # A disconnect listener may itself call close. Keep admission closed
        # until all callers finish, without holding the drain lock over callbacks.
        self._closing += 1
        try:
            failure = await self._stop_readers()
            if asyncio.current_task() not in self._notifications:
                # A listener may join an already running kit.close(). Recheck
                # its callers on each wake so it never waits for itself.
                await wait_for_unspared(lambda: self._notifications - spared_by_close())
            if failure is not None:
                raise failure
        finally:
            self._closing -= 1
        logger.info("LocalVideoBackend closed")

    async def _stop_readers(self) -> BaseException | None:
        async with self._drain:
            for capture in self._captures.values():
                capture.stop.set()
            sessions = list(self._sessions.values())
            results = await asyncio.gather(
                *(self.disconnect(session) for session in sessions), return_exceptions=True
            )
            for result in results:
                if isinstance(result, BaseException):
                    return result
            self._sessions.clear()
            return None

    # -------------------------------------------------------------------------
    # Capture control
    # -------------------------------------------------------------------------

    def _active_capture(self, session: VideoSession) -> _Capture:
        capture = self._captures.get(session.id)
        if (
            self._closing
            or self._sessions.get(session.id) is not session
            or session.state == VideoSessionState.ENDED
            or capture is None
        ):
            raise RuntimeError("Camera session is unavailable")
        return capture

    async def start_capture(self, session: VideoSession) -> None:
        """Start or resume capture on this session's original frame timeline."""
        capture = self._active_capture(session)
        if capture.thread is not None and capture.stop.is_set():
            # A previous stop may have been cancelled while waiting for a read.
            await self.stop_capture(session)
            capture = self._active_capture(session)
        if capture.thread is not None:
            logger.warning("Capture already active for session %s", session.id[:8])
            return

        # A stopped reader may still have several joiners. Give the next one
        # its own release result while keeping the same frame timeline.
        capture = _Capture(started=capture.started, sequence=capture.sequence)
        self._captures[session.id] = capture
        self._start_reader(session, capture)
        for callback in tuple(self._session_ready_callbacks):
            if (
                self._captures.get(session.id) is not capture
                or capture.stop.is_set()
                or session.state == VideoSessionState.ENDED
            ):
                return
            result = callback(session)
            if hasattr(result, "__await__"):
                await result
        logger.info("Capture started for session %s", session.id[:8])

    def _start_reader(self, session: VideoSession, capture: _Capture) -> None:
        cap = self._cv2.VideoCapture(self._device)
        try:
            width, height = self._configure(cap)
            capture.thread = threading.Thread(
                target=self._capture_loop,
                args=(session, cap, capture, width, height, asyncio.get_running_loop()),
                name=f"video-capture-{session.id[:8]}",
                daemon=True,
            )
            capture.thread.start()
        except Exception:
            capture.thread = None
            cap.release()
            raise

    def _configure(self, cap: _cv2_type.VideoCapture) -> tuple[int, int]:
        if not cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera device {self._device}. "
                "Check that a camera is connected and not in use."
            )

        cap.set(self._cv2.CAP_PROP_FRAME_WIDTH, self._width)
        cap.set(self._cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        cap.set(self._cv2.CAP_PROP_FPS, self._fps)

        # Read actual dimensions (camera may not support requested size)
        actual_w = int(cap.get(self._cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(self._cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(self._cv2.CAP_PROP_FPS)
        logger.info(
            "Camera opened: %dx%d @ %.1f fps (requested %dx%d @ %d fps)",
            actual_w,
            actual_h,
            actual_fps,
            self._width,
            self._height,
            self._fps,
        )

        return actual_w, actual_h

    async def stop_capture(self, session: VideoSession) -> None:
        """Stop capturing and release the camera for a session."""
        capture = self._captures.get(session.id)
        if self._sessions.get(session.id) is not session or not capture or not capture.thread:
            return
        thread = capture.thread
        capture.stop.set()
        await asyncio.to_thread(thread.join, 3.0)
        if thread.is_alive():
            raise RuntimeError("Camera worker did not stop within three seconds")
        if capture.thread is thread:
            capture.thread = None
        if capture.release_error is not None:
            raise RuntimeError("Camera release failed") from capture.release_error
        logger.info("Capture stopped for session %s", session.id[:8])

    def _camera_lost(self, session: VideoSession, stop: threading.Event) -> None:
        """A deliberate stop or a later capture wins over a queued read failure."""
        capture = self._captures.get(session.id)
        if not capture or capture.stop is not stop or stop.is_set():
            return
        self._captures.pop(session.id)
        session.state = VideoSessionState.ENDED
        task = asyncio.create_task(self._notify_disconnect(session))
        self._notifications.add(task)
        task.add_done_callback(self._notifications.discard)

    async def _notify_disconnect(self, session: VideoSession) -> None:
        for callback in tuple(self._disconnect_callbacks):
            try:
                # A close() a listener runs in a task it awaits (gather) must
                # not wait for this notification, which waits for it.
                with awaited_by_the_current_task():
                    result = callback(session)
                    if hasattr(result, "__await__"):
                        await result
            except Exception:
                logger.exception("Camera disconnect callback failed for %s", session.id[:8])

    # -------------------------------------------------------------------------
    # Capture thread
    # -------------------------------------------------------------------------

    def _capture_loop(
        self,
        session: VideoSession,
        cap: _cv2_type.VideoCapture,
        capture: _Capture,
        width: int,
        height: int,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        """Keep camera reads and release on the same thread, even after a timeout."""
        stop = capture.stop
        first = True
        callbacks = tuple(self._video_received_callbacks)
        try:
            while not stop.is_set():
                started = time.monotonic()
                ok, bgr_frame = cap.read()
                if stop.is_set():
                    return
                if not ok:
                    logger.warning("Camera read failed for session %s", session.id[:8])
                    return
                rgb = self._cv2.cvtColor(bgr_frame, self._cv2.COLOR_BGR2RGB)
                frame = VideoFrame(
                    data=rgb.tobytes(),
                    codec="raw_rgb24",
                    width=width,
                    height=height,
                    timestamp_ms=(time.monotonic() - capture.started) * 1000.0,
                    keyframe=first,
                    sequence=capture.sequence,
                )
                if stop.is_set():
                    return
                first = False
                capture.sequence += 1
                for callback in callbacks:
                    loop.call_soon_threadsafe(callback, session, frame)
                stop.wait(max(0.0, 1.0 / self._fps - (time.monotonic() - started)))
        except Exception:
            logger.exception("Camera capture failed for session %s", session.id[:8])
        finally:
            try:
                cap.release()
            except Exception as exc:
                capture.release_error = exc
                logger.exception("Camera release failed for session %s", session.id[:8])
            if not stop.is_set() and not loop.is_closed():
                loop.call_soon_threadsafe(self._camera_lost, session, stop)

    # -------------------------------------------------------------------------
    # Callback registration
    # -------------------------------------------------------------------------

    def on_video_received(self, callback: VideoReceivedCallback) -> None:
        self._video_received_callbacks.append(callback)

    def on_session_ready(self, callback: VideoSessionReadyCallback) -> None:
        self._session_ready_callbacks.append(callback)

    def on_client_disconnected(self, callback: VideoDisconnectCallback) -> None:
        self._disconnect_callbacks.append(callback)
