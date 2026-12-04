"""Tests for WebSocketAvatarProvider (video/avatar/websocket.py)."""

from __future__ import annotations

import importlib
import struct
import sys
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import httpx2
import pytest

from roomkit.video.avatar.websocket import WebSocketAvatarProvider


def _make_frame_bytes(w: int, h: int) -> bytes:
    """Build a valid wire-format frame: 2B width BE + 2B height BE + RGB24 data."""
    header = struct.pack("!HH", w, h)
    pixel_data = b"\x00" * (w * h * 3)
    return header + pixel_data


def _fake_ws_modules() -> dict[str, SimpleNamespace]:
    """Build the fake module dict for patching websocket imports."""
    fake_ws_mod = SimpleNamespace(
        sync=SimpleNamespace(
            client=SimpleNamespace(connect=MagicMock),
        ),
    )
    return {
        "websockets": fake_ws_mod,
        "websockets.sync": fake_ws_mod.sync,
        "websockets.sync.client": fake_ws_mod.sync.client,
    }


class TestWebSocketAvatarProvider:
    def test_constructor(self) -> None:
        with patch.dict(sys.modules, _fake_ws_modules()):
            importlib.invalidate_caches()
            from roomkit.video.avatar.websocket import WebSocketAvatarProvider

            provider = WebSocketAvatarProvider(
                "http://localhost:8765",
                fps=25,
            )
            assert provider.name == "websocket"
            assert provider.fps == 25
            assert provider.is_started is False

    def test_parse_frame_valid(self) -> None:
        with patch.dict(sys.modules, _fake_ws_modules()):
            importlib.invalidate_caches()
            from roomkit.video.avatar.websocket import WebSocketAvatarProvider

            provider = WebSocketAvatarProvider("http://localhost:8765")
            data = _make_frame_bytes(2, 2)
            frame = provider._parse_frame(data)
            assert frame is not None
            assert frame.width == 2
            assert frame.height == 2
            assert frame.codec == "raw_rgb24"

    def test_parse_frame_too_small(self) -> None:
        with patch.dict(sys.modules, _fake_ws_modules()):
            importlib.invalidate_caches()
            from roomkit.video.avatar.websocket import WebSocketAvatarProvider

            provider = WebSocketAvatarProvider("http://localhost:8765")
            result = provider._parse_frame(b"\x00\x01")
            assert result is None

    async def test_stop_when_not_started(self) -> None:
        with patch.dict(sys.modules, _fake_ws_modules()):
            importlib.invalidate_caches()
            from roomkit.video.avatar.websocket import WebSocketAvatarProvider

            provider = WebSocketAvatarProvider("http://localhost:8765")
            await provider.stop()
            assert provider.is_started is False


# ---------------------------------------------------------------------------
# A lifecycle call without an answer is a result, not an error
# ---------------------------------------------------------------------------

_FRAME = _make_frame_bytes(2, 2)


def _refused(path: str, request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError("refused", request=request)


def _slow(path: str, request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ReadTimeout("slow", request=request)


def _status_500(path: str, request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(500)


def _answered(path: str, request: httpx2.Request) -> httpx2.Response:
    if path == "/start":
        return httpx2.Response(200, json={"fps": 25})
    return httpx2.Response(200, content=_FRAME)


_Answer = Callable[[str, httpx2.Request], httpx2.Response]
_ANSWERS: dict[str, _Answer] = {
    "answered": _answered,
    "status-500": _status_500,
    "connect-error": _refused,
    "read-timeout": _slow,
}


def _serve(monkeypatch: pytest.MonkeyPatch, answer: _Answer, *, on: str) -> list[str]:
    """Swap httpx2's clients, async and sync, for ones whose requests to *on*
    get *answer*, and the others a plain success; returns the paths asked."""
    paths: list[str] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        paths.append(path)
        return (answer if path == on else _answered)(path, request)

    def answering(client: type[Any]) -> type[Any]:
        class Answering(client):
            def __init__(self, **kwargs: Any) -> None:
                super().__init__(transport=httpx2.MockTransport(handle), **kwargs)

        return Answering

    monkeypatch.setattr(httpx2, "AsyncClient", answering(httpx2.AsyncClient))
    monkeypatch.setattr(httpx2, "Client", answering(httpx2.Client))
    return paths


@pytest.mark.parametrize(
    ("answer", "fps"),
    [("answered", 25), ("status-500", 30), ("connect-error", 30), ("read-timeout", 30)],
)
async def test_start_without_an_answer_starts_at_the_configured_rate(
    answer: str, fps: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, _ANSWERS[answer], on="/start")
    avatar = WebSocketAvatarProvider("http://avatar.test", fps=30)

    await avatar.start(b"png")
    try:
        assert avatar.is_started
        assert avatar.fps == fps
    finally:
        await avatar.stop()


@pytest.mark.parametrize("answer", ["status-500", "connect-error", "read-timeout"])
async def test_an_idle_frame_without_an_answer_is_none(
    answer: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _serve(monkeypatch, _ANSWERS[answer], on="/idle_frame")
    avatar = WebSocketAvatarProvider("http://avatar.test")
    await avatar.start(b"png")
    try:
        assert avatar.get_idle_frame() is None
    finally:
        await avatar.stop()

    # A refused status restarts the session and asks again.
    again = ["/start", "/idle_frame"] if answer == "status-500" else []
    assert paths == ["/start", "/idle_frame", *again, "/stop"]


async def test_an_idle_frame_is_read_from_the_service(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, _answered, on="/idle_frame")
    avatar = WebSocketAvatarProvider("http://avatar.test")
    await avatar.start(b"png")
    try:
        frame = avatar.get_idle_frame()
    finally:
        await avatar.stop()

    assert frame is not None and (frame.width, frame.height) == (2, 2)
