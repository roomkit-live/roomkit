"""Local webcam lifecycle against an in-memory capture device."""

from __future__ import annotations

import asyncio
import threading
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from roomkit import RoomKit, VideoChannel
from roomkit.video.backends.local import LocalVideoBackend
from roomkit.video.base import VideoSessionState
from roomkit.video.video_frame import VideoFrame


@pytest.fixture(autouse=True)
def cv2(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace the optional OpenCV import even in a camera-equipped environment."""
    module = MagicMock(CAP_PROP_FRAME_WIDTH=3, CAP_PROP_FRAME_HEIGHT=4, CAP_PROP_FPS=5)
    monkeypatch.setattr("roomkit.video.backends.local._import_cv2", lambda: module)
    return module


class TestLocalVideoBackendSession:
    async def test_connect_creates_session(self) -> None:
        backend = LocalVideoBackend()
        session = await backend.connect("room-1", "user-1", "video-1")
        assert session.room_id == "room-1"
        assert session.participant_id == "user-1"
        assert session.state == VideoSessionState.ACTIVE
        assert session.metadata["device"] == 0
        assert session.metadata["fps"] == 30

    async def test_get_session(self) -> None:
        backend = LocalVideoBackend()
        session = await backend.connect("room-1", "user-1", "video-1")
        assert backend.get_session(session.id) is session
        assert backend.get_session("nonexistent") is None

    async def test_list_sessions(self) -> None:
        backend = LocalVideoBackend()
        await backend.connect("room-1", "user-1", "video-1")
        await backend.connect("room-1", "user-2", "video-1")
        await backend.connect("room-2", "user-3", "video-1")
        assert len(backend.list_sessions("room-1")) == 2
        assert len(backend.list_sessions("room-2")) == 1

    async def test_disconnect_sets_ended(self) -> None:
        backend = LocalVideoBackend()
        session = await backend.connect("room-1", "user-1", "video-1")
        await backend.disconnect(session)
        stored = backend.get_session(session.id)
        assert stored is not None
        assert stored.state == VideoSessionState.ENDED

    async def test_close_clears_sessions(self) -> None:
        backend = LocalVideoBackend()
        session = await backend.connect("room-1", "user-1", "video-1")
        await backend.close()
        assert backend.get_session(session.id) is None
        assert backend.list_sessions("room-1") == []


class TestLocalVideoBackendCapture:
    async def test_start_capture_with_mock_camera(self, cv2: MagicMock) -> None:
        backend = LocalVideoBackend(fps=10, width=320, height=240)
        session = await backend.connect("room-1", "user-1", "video-1")

        received_frames: asyncio.Queue[VideoFrame] = asyncio.Queue()
        backend.on_video_received(lambda _, frame: received_frames.put_nowait(frame))
        fake_frame = MagicMock()
        fake_frame.tobytes.return_value = bytes(240 * 320 * 3)
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FRAME_WIDTH: 320,
            cv2.CAP_PROP_FRAME_HEIGHT: 240,
            cv2.CAP_PROP_FPS: 10.0,
        }.get(prop, 0)
        mock_cap.read.return_value = (True, fake_frame)

        with (
            patch.object(backend._cv2, "VideoCapture", return_value=mock_cap),
            patch.object(backend._cv2, "cvtColor", return_value=fake_frame),
        ):
            await backend.start_capture(session)
            frame = await asyncio.wait_for(received_frames.get(), 1)
            await backend.stop_capture(session)

        assert frame.codec == "raw_rgb24"
        assert frame.width == 320
        assert frame.height == 240  # actual from mock get()
        assert frame.sequence == 0
        assert frame.keyframe is True

    async def test_resume_preserves_the_session_clock_in_a_room(self, cv2: MagicMock) -> None:
        camera = LocalVideoBackend()
        channel = VideoChannel("video", backend=camera)
        lost = asyncio.Event()
        camera.on_client_disconnected(lambda _: lost.set())
        frames: asyncio.Queue[VideoFrame] = asyncio.Queue()
        channel.add_media_tap(lambda _, frame: frames.put_nowait(frame))
        kit = RoomKit()
        kit.register_channel(channel)
        device = MagicMock()
        device.get.return_value = 1
        device.read.return_value = (True, object())
        rgb = MagicMock()
        rgb.tobytes.return_value = b"rgb"
        try:
            room = await kit.create_room()
            await kit.attach_channel(room.id, "video")
            session = await kit.join(room.id, "video", participant_id="alice")
            with (
                patch.object(cv2, "VideoCapture", return_value=device),
                patch.object(cv2, "cvtColor", return_value=rgb),
            ):
                await camera.start_capture(session)
                await asyncio.wait_for(frames.get(), 1)
                before = await asyncio.wait_for(frames.get(), 1)
                await camera.stop_capture(session)
                while not frames.empty():
                    before = frames.get_nowait()
                await camera.start_capture(session)
                after = await asyncio.wait_for(frames.get(), 1)
                assert after.sequence == before.sequence + 1
                assert after.timestamp_ms is not None and before.timestamp_ms is not None
                assert after.timestamp_ms > before.timestamp_ms
                assert after.keyframe
                await kit.leave(session)
                assert device.release.call_count == 2
                assert not lost.is_set()
        finally:
            await kit.close()

    @pytest.mark.parametrize("raises", [False, True])
    async def test_read_failure_releases_and_disconnects_once(
        self, cv2: MagicMock, raises: bool
    ) -> None:
        backend = LocalVideoBackend()
        session = await backend.connect("room", "alice", "camera")
        lost = asyncio.Event()
        notified = AsyncMock()
        backend.on_client_disconnected(notified)
        backend.on_client_disconnected(lambda _: lost.set())
        device = MagicMock()
        device.get.return_value = 1
        if raises:
            device.read.side_effect = OSError("camera unplugged")
        else:
            device.read.return_value = (False, None)
        try:
            with patch.object(cv2, "VideoCapture", return_value=device):
                await backend.start_capture(session)
                await asyncio.wait_for(lost.wait(), 1)
                assert backend.get_session(session.id) is session
                assert session.state == VideoSessionState.ENDED
                assert not backend.list_sessions("room")
                with pytest.raises(RuntimeError, match="unavailable"):
                    await backend.start_capture(session)
                await backend.disconnect(session)
        finally:
            await backend.close()
        notified.assert_awaited_once_with(session)
        device.release.assert_called_once()

    async def test_camera_loss_during_ready_stops_later_ready_callbacks(
        self, cv2: MagicMock
    ) -> None:
        backend = LocalVideoBackend()
        session = await backend.connect("room", "alice", "camera")
        lost = asyncio.Event()
        order = []

        async def on_ready(_):
            order.append("ready")
            await asyncio.wait_for(lost.wait(), 1)

        def on_loss(_):
            order.append("lost")
            lost.set()

        backend.on_session_ready(on_ready)
        backend.on_session_ready(lambda _: order.append("late"))
        backend.on_client_disconnected(on_loss)
        cv2.VideoCapture.return_value.read.return_value = (False, None)
        try:
            await backend.start_capture(session)
            assert order == ["ready", "lost"]
        finally:
            await backend.close()

    async def test_close_rejects_new_connections_while_releasing(self, cv2: MagicMock) -> None:
        backend = LocalVideoBackend()
        session = await backend.connect("room", "alice", "camera")
        releasing, resume = asyncio.Event(), threading.Event()
        loop = asyncio.get_running_loop()

        def release():
            loop.call_soon_threadsafe(releasing.set)
            resume.wait(timeout=2)

        cv2.VideoCapture.return_value.release.side_effect = release
        cv2.VideoCapture.return_value.read.return_value = (False, None)
        await backend.start_capture(session)
        close = asyncio.create_task(backend.close())
        try:
            await asyncio.wait_for(releasing.wait(), 1)
            with pytest.raises(RuntimeError, match="closing"):
                await backend.connect("room", "bob", "another")
        finally:
            resume.set()
            await close

    async def test_close_keeps_admission_closed_until_disconnect_callbacks_return(
        self, cv2: MagicMock
    ) -> None:
        backend = LocalVideoBackend()
        session = await backend.connect("room", "alice", "camera")
        entered, resume = asyncio.Event(), asyncio.Event()

        async def on_loss(_):
            entered.set()
            await resume.wait()
            await backend.close()

        backend.on_client_disconnected(on_loss)
        cv2.VideoCapture.return_value.read.return_value = (False, None)
        await backend.start_capture(session)
        await asyncio.wait_for(entered.wait(), 1)
        close = asyncio.create_task(backend.close())
        try:
            async with asyncio.timeout(1):
                while backend.get_session(session.id) is not None:
                    await asyncio.sleep(0)
            with pytest.raises(RuntimeError, match="closing"):
                await backend.connect("room", "bob", "another")
        finally:
            resume.set()
            await asyncio.wait_for(close, 1)

    async def test_concurrent_stop_and_close_share_the_release_error(self, cv2: MagicMock) -> None:
        backend = LocalVideoBackend()
        session = await backend.connect("room", "alice", "camera")
        releasing, resume = asyncio.Event(), threading.Event()
        loop = asyncio.get_running_loop()

        def release():
            loop.call_soon_threadsafe(releasing.set)
            resume.wait(timeout=2)
            raise OSError("release failed")

        device = cv2.VideoCapture.return_value
        device.release.side_effect = release
        device.read.return_value = (True, object())
        cv2.cvtColor.return_value.tobytes.return_value = b"rgb"
        await backend.start_capture(session)
        stop = asyncio.create_task(backend.stop_capture(session))
        await asyncio.wait_for(releasing.wait(), 1)
        close = asyncio.create_task(backend.close())
        try:
            async with asyncio.timeout(1):
                while session.state != VideoSessionState.ENDED:
                    await asyncio.sleep(0)
        finally:
            resume.set()
        results = await asyncio.gather(stop, close, return_exceptions=True)
        assert all(isinstance(result, RuntimeError) for result in results)
        device.release.assert_called_once()
        await backend.close()

    async def test_close_reports_release_failure_after_stopping_both_readers(
        self, cv2: MagicMock
    ) -> None:
        backend = LocalVideoBackend()
        first = await backend.connect("room", "alice", "one")
        second = await backend.connect("room", "bob", "two")
        devices = [MagicMock(), MagicMock()]
        cv2.VideoCapture.side_effect = devices
        for device in devices:
            device.read.return_value = (True, object())
        cv2.cvtColor.return_value.tobytes.return_value = b"rgb"
        devices[0].release.side_effect = OSError("release failed")
        await backend.start_capture(first)
        await backend.start_capture(second)
        with pytest.raises(RuntimeError, match="release"):
            await backend.close()
        for device in devices:
            device.release.assert_called_once()
        assert second.state == VideoSessionState.ENDED
        await backend.close()

    async def test_stop_capture_releases_camera(self) -> None:
        backend = LocalVideoBackend()
        session = await backend.connect("room-1", "user-1", "video-1")

        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.return_value = 640
        mock_cap.read.return_value = (False, None)  # Immediately fail reads

        with patch.object(backend._cv2, "VideoCapture", return_value=mock_cap):
            await backend.start_capture(session)
            await backend.stop_capture(session)

        mock_cap.release.assert_called_once()

    async def test_session_ready_callback_fires(self) -> None:
        backend = LocalVideoBackend()
        session = await backend.connect("room-1", "user-1", "video-1")

        ready_sessions = []
        backend.on_session_ready(lambda s: ready_sessions.append(s))

        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.return_value = 640
        mock_cap.read.return_value = (False, None)

        with patch.object(backend._cv2, "VideoCapture", return_value=mock_cap):
            await backend.start_capture(session)
            await backend.stop_capture(session)

        assert len(ready_sessions) == 1
        assert ready_sessions[0].id == session.id

    async def test_camera_not_opened_raises(self) -> None:
        backend = LocalVideoBackend()
        session = await backend.connect("room-1", "user-1", "video-1")

        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = False

        with (
            patch.object(backend._cv2, "VideoCapture", return_value=mock_cap),
            pytest.raises(RuntimeError, match="Cannot open camera"),
        ):
            await backend.start_capture(session)

    async def test_double_start_is_noop(self) -> None:
        backend = LocalVideoBackend()
        session = await backend.connect("room-1", "user-1", "video-1")

        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.return_value = 640
        mock_cap.read.return_value = (False, None)

        with patch.object(backend._cv2, "VideoCapture", return_value=mock_cap):
            await backend.start_capture(session)
            await backend.start_capture(session)  # no-op
            backend._cv2.VideoCapture.assert_called_once()
            await backend.stop_capture(session)


class TestLocalVideoBackendExport:
    def test_lazy_getter(self) -> None:
        from roomkit.video import get_local_video_backend

        cls = get_local_video_backend()
        assert cls is LocalVideoBackend
