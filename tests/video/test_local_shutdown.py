"""Shutdown, cancellation and disconnect notifications on a local camera."""

from __future__ import annotations

import asyncio
import threading
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from roomkit import RoomKit, VideoChannel
from roomkit.video.backends.local import LocalVideoBackend
from roomkit.video.base import VideoSessionState


@pytest.fixture
def cv2(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    module = MagicMock()
    module.VideoCapture.return_value.get.return_value = 1
    module.cvtColor.return_value.tobytes.return_value = b"rgb"
    monkeypatch.setattr("roomkit_providers.video._local._import_cv2", lambda: module)
    return module


class TestLocalCameraShutdown:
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

    @pytest.mark.parametrize(
        "through",
        [lambda work: asyncio.gather(work), asyncio.create_task],
        ids=["gather", "task"],
    )
    async def test_a_listener_may_close_the_backend_from_a_task_it_awaits(
        self, cv2: MagicMock, through: Any
    ) -> None:
        backend = LocalVideoBackend()
        session = await backend.connect("room", "alice", "camera")
        closed = asyncio.Event()

        async def on_loss(_):
            await through(backend.close())
            closed.set()

        backend.on_client_disconnected(on_loss)
        cv2.VideoCapture.return_value.read.return_value = (False, None)
        await backend.start_capture(session)
        await asyncio.wait_for(closed.wait(), 1)

    async def test_disconnect_can_join_kit_close(self, cv2: MagicMock) -> None:
        backend = LocalVideoBackend()
        kit = RoomKit()
        kit.register_channel(VideoChannel("camera", backend=backend))
        room = await kit.create_room()
        await kit.attach_channel(room.id, "camera")
        session = await kit.join(room.id, "camera", participant_id="alice")
        entered, resume, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def on_loss(_):
            entered.set()
            await resume.wait()
            await kit.close()
            closed.set()

        backend.on_client_disconnected(on_loss)
        cv2.VideoCapture.return_value.read.return_value = (False, None)
        await backend.start_capture(session)
        await asyncio.wait_for(entered.wait(), 1)
        close = asyncio.create_task(kit.close())
        async with asyncio.timeout(2):
            while backend.get_session(session.id) is not None:
                await asyncio.sleep(0)
            resume.set()
            await closed.wait()
            await close

    async def test_release_error_waits_for_other_camera_notification(self, cv2: MagicMock) -> None:
        backend = LocalVideoBackend()
        first = await backend.connect("room", "alice", "one")
        second = await backend.connect("room", "bob", "two")
        entered, resume, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def on_loss(_):
            entered.set()
            await resume.wait()
            finished.set()

        backend.on_client_disconnected(on_loss)
        devices = [MagicMock(), MagicMock()]
        cv2.VideoCapture.side_effect = devices
        devices[0].read.return_value = (False, None)
        devices[1].read.return_value = (True, object())
        devices[1].release.side_effect = OSError("release failed")
        await backend.start_capture(first)
        await asyncio.wait_for(entered.wait(), 1)
        await backend.start_capture(second)
        drain = backend._stop_readers

        async def drain_then_resume():
            try:
                return await drain()
            finally:
                # Wake the listener without giving it a chance to run before
                # close decides whether to propagate the failure immediately.
                resume.set()

        try:
            with patch.object(backend, "_stop_readers", drain_then_resume):
                with pytest.raises(RuntimeError, match="release"):
                    async with asyncio.timeout(1):
                        await backend.close()
                assert finished.is_set()
        finally:
            resume.set()
            await backend.close()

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
        for result in results:
            assert isinstance(result, RuntimeError)
            assert "release" in str(result)
            assert isinstance(result.__cause__, OSError)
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
        devices[0].release.side_effect = OSError("release failed")
        await backend.start_capture(first)
        await backend.start_capture(second)
        with pytest.raises(RuntimeError, match="release"):
            await backend.close()
        for device in devices:
            device.release.assert_called_once()
        assert second.state == VideoSessionState.ENDED
        await backend.close()
