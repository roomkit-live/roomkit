"""Tests for WebSocketAvatarProvider (video/avatar/websocket.py)."""

from __future__ import annotations

import asyncio
import importlib
import json
import struct
import sys
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import httpx2
import pytest
import websockets.sync.client
from roomkit_providers.video import WebSocketAvatarProvider

from tests.environment_proxies import set_proxy_environment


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
            from roomkit_providers.video import WebSocketAvatarProvider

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
            from roomkit_providers.video import WebSocketAvatarProvider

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
            from roomkit_providers.video import WebSocketAvatarProvider

            provider = WebSocketAvatarProvider("http://localhost:8765")
            result = provider._parse_frame(b"\x00\x01")
            assert result is None

    async def test_stop_when_not_started(self) -> None:
        with patch.dict(sys.modules, _fake_ws_modules()):
            importlib.invalidate_caches()
            from roomkit_providers.video import WebSocketAvatarProvider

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


@dataclass
class _Hold:
    """Holds the async client's request to *path* until ``released`` is set;
    ``held`` is set once it is."""

    path: str
    held: asyncio.Event = field(default_factory=asyncio.Event)
    released: asyncio.Event = field(default_factory=asyncio.Event)


def _serve(
    monkeypatch: pytest.MonkeyPatch, answer: _Answer, *, on: str, hold: _Hold | None = None
) -> list[str]:
    """Swap httpx2's clients, async and sync, for ones whose requests to *on*
    get *answer*, and the others a plain success; returns the paths asked,
    in the order they came. *hold* holds one request of the async client."""
    paths: list[str] = []

    def answer_to(request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        return (answer if path == on else _answered)(path, request)

    def handle(request: httpx2.Request) -> httpx2.Response:
        paths.append(request.url.path)
        return answer_to(request)

    async def handle_held(request: httpx2.Request) -> httpx2.Response:
        paths.append(request.url.path)
        if hold is not None and request.url.path == hold.path:
            hold.held.set()
            await hold.released.wait()
        return answer_to(request)

    def answering(client: type[Any], handler: Callable[..., Any]) -> type[Any]:
        class Answering(client):
            def __init__(self, **kwargs: Any) -> None:
                super().__init__(transport=httpx2.MockTransport(handler), **kwargs)

        return Answering

    monkeypatch.setattr(httpx2, "AsyncClient", answering(httpx2.AsyncClient, handle_held))
    monkeypatch.setattr(httpx2, "Client", answering(httpx2.Client, handle))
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


@dataclass
class _Service:
    """An avatar service's URL, and the connections to it still open.
    ``hold(path)`` holds the next answer to *path* until ``release()``;
    ``held`` is set once one is held."""

    url: str
    open: int = 0
    none_open: asyncio.Event = field(default_factory=asyncio.Event)
    held: asyncio.Event = field(default_factory=asyncio.Event)
    released: asyncio.Event = field(default_factory=asyncio.Event)
    holding: str | None = None

    def hold(self, path: str) -> None:
        self.holding = path

    def release(self) -> None:
        self.released.set()


_BODIES = {"/start": json.dumps({"fps": 25}).encode(), "/idle_frame": _FRAME, "/stop": b"{}"}


def _content_length(head: str) -> int:
    for line in head.split("\r\n"):
        name, _, value = line.partition(":")
        if name.strip().lower() == "content-length":
            return int(value)
    return 0


@asynccontextmanager
async def _avatar_service() -> AsyncIterator[_Service]:
    """An avatar service on loopback: it answers ``POST /start``, ``GET
    /idle_frame`` and ``POST /stop`` on connections it keeps alive, and counts
    the connections the clients have not closed."""
    service = _Service("")
    service.none_open.set()
    writers: list[asyncio.StreamWriter] = []

    async def answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        writers.append(writer)
        service.open += 1
        service.none_open.clear()
        try:
            while True:
                head = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1")
                await reader.readexactly(_content_length(head))
                path = head.split(" ", 2)[1]
                if path == service.holding:
                    service.holding = None
                    service.held.set()
                    await service.released.wait()
                body = _BODIES[path]
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body)
                )
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass  # the client closed the connection
        finally:
            service.open -= 1
            if service.open == 0:
                service.none_open.set()
            writer.close()

    server = await asyncio.start_server(answer, "127.0.0.1", 0)
    try:
        service.url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        yield service
    finally:
        for writer in writers:
            writer.close()
        server.close()
        await server.wait_closed()


@pytest.mark.parametrize("starts", [1, 2], ids=["started-once", "started-twice"])
async def test_an_idle_frame_is_read_and_stop_closes_every_connection(
    starts: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_proxy_environment(monkeypatch)
    async with _avatar_service() as service:
        avatar = WebSocketAvatarProvider(service.url)
        kept = []
        for _ in range(starts):
            await avatar.start(b"png")
            # Held here, so that only the sync client's close(), not the
            # collector, can end the connection it keeps alive.
            kept.append(avatar._transport.client)
            frame = await asyncio.to_thread(avatar.get_idle_frame)
        assert service.open == 1

        await avatar.stop()

        await asyncio.wait_for(service.none_open.wait(), 1)
        del kept

    assert frame is not None and (frame.width, frame.height) == (2, 2)


@pytest.mark.parametrize("story", ["two-stops", "stop-during-start"])
async def test_a_stop_racing_a_start_or_a_stop_ends_stopped(
    story: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """start() and stop() run one at a time (RMK-2390): two stops at once
    raised AttributeError, and a stop during a start left the avatar
    started."""
    set_proxy_environment(monkeypatch)
    async with _avatar_service() as service:
        avatar = WebSocketAvatarProvider(service.url)
        if story == "two-stops":
            await avatar.start(b"png")
            service.hold("/stop")
            first = avatar.stop()
        else:
            service.hold("/start")
            first = avatar.start(b"png")
        running = asyncio.create_task(first)
        await asyncio.wait_for(service.held.wait(), 1)
        following = asyncio.create_task(avatar.stop())
        await asyncio.sleep(0)
        service.release()
        await asyncio.wait_for(asyncio.gather(running, following), 1)

        assert avatar.is_started is False
        await asyncio.wait_for(service.none_open.wait(), 1)


class _SlowToCloseSocket:
    """A sync WebSocket whose close() waits, as a close waits for the
    server's answer, until the event loop lets it end."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self.closing = asyncio.Event()
        self.may_end = threading.Event()
        self.ended_when_let: bool | None = None

    def send(self, data: bytes) -> None:
        pass

    def recv(self, timeout: float | None = None) -> bytes:
        return b""  # the end of a turn's frames

    def close(self) -> None:
        self._loop.call_soon_threadsafe(self.closing.set)
        # On the loop, nothing lets it end: it waits out the bound.
        self.ended_when_let = self.may_end.wait(timeout=0.5)


async def test_stop_closes_the_audio_socket_off_the_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The close of the sync audio socket runs in a thread (RMK-2390): on
    the loop it held every other task for up to its 2 s close timeout."""
    _serve(monkeypatch, _answered, on="/start")
    socket = _SlowToCloseSocket(asyncio.get_running_loop())
    monkeypatch.setattr(websockets.sync.client, "connect", lambda url, **_: closing(socket))
    avatar = WebSocketAvatarProvider("http://avatar.test")
    await avatar.start(b"png")
    assert avatar.feed_audio(b"\x00\x00") == []

    stopping = asyncio.create_task(avatar.stop())
    await asyncio.wait_for(socket.closing.wait(), 1)
    socket.may_end.set()
    await asyncio.wait_for(stopping, 1)

    assert socket.ended_when_let is True


class _AudioSocket:
    """A sync audio socket whose recv() answers the end of a turn; with
    ``slow_close``, close() waits until ``may_close`` is set."""

    def __init__(self, loop: asyncio.AbstractEventLoop, *, slow_close: bool) -> None:
        self._loop = loop
        self._slow_close = slow_close
        self.closing = asyncio.Event()
        self.may_close = threading.Event()
        self.closed = threading.Event()

    def send(self, data: bytes) -> None:
        pass

    def recv(self, timeout: float | None = None) -> bytes:
        return b""

    def close(self) -> None:
        self._loop.call_soon_threadsafe(self.closing.set)
        if self._slow_close:
            self.may_close.wait(timeout=1)
        self.closed.set()


@pytest.mark.parametrize("story", ["fed-during-close", "connecting"])
async def test_a_feed_from_a_thread_during_stop_leaves_no_socket_open(
    story: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A feed from a worker thread, as an AudioVideoChannel's close leaves
    its avatar worker feeding, leaves no audio socket open once stop() ends
    (RMK-2390): one that began during stop()'s threaded close, and one
    connecting when stop() ran, each opened a socket nothing closed. The
    one connecting fails while stop()'s POST /stop is under way, its HTTP
    client still open: it restarts nothing."""
    hold = _Hold("/stop")
    paths = _serve(
        monkeypatch, _answered, on="/start", hold=hold if story == "connecting" else None
    )
    loop = asyncio.get_running_loop()
    sockets: list[_AudioSocket] = []
    connecting = asyncio.Event()
    may_connect = threading.Event()

    def connect(url: str, **_: Any) -> closing[_AudioSocket]:
        first = not sockets
        socket = _AudioSocket(loop, slow_close=story == "fed-during-close")
        sockets.append(socket)
        if first:
            loop.call_soon_threadsafe(connecting.set)
        if story == "connecting" and first:
            may_connect.wait(timeout=1)
        return closing(socket)

    monkeypatch.setattr(websockets.sync.client, "connect", connect)
    avatar = WebSocketAvatarProvider("http://avatar.test")
    await avatar.start(b"png")

    if story == "fed-during-close":
        assert avatar.feed_audio(b"\x00\x00") == []
        stopping = asyncio.create_task(avatar.stop())
        await asyncio.wait_for(sockets[0].closing.wait(), 1)
        fed = await asyncio.wait_for(asyncio.to_thread(avatar.feed_audio, b"\x00\x00"), 1)
        sockets[0].may_close.set()
        await asyncio.wait_for(stopping, 1)
    else:
        feeding = asyncio.create_task(asyncio.to_thread(avatar.feed_audio, b"\x00\x00"))
        await asyncio.wait_for(connecting.wait(), 1)
        stopping = asyncio.create_task(avatar.stop())
        await asyncio.wait_for(hold.held.wait(), 1)
        may_connect.set()
        fed = await asyncio.wait_for(feeding, 1)
        hold.released.set()
        await asyncio.wait_for(stopping, 1)

    assert fed == []
    assert [socket.closed.is_set() for socket in sockets] == [True]
    assert paths == ["/start", "/stop"]


async def test_two_threads_feeding_at_once_keep_one_socket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two worker threads that feed at once, as an AudioVideoChannel's
    worker per call does, keep one audio socket, which stop() closes
    (RMK-2390): each opened one, and the first, replaced, stayed open."""
    _serve(monkeypatch, _answered, on="/start")
    loop = asyncio.get_running_loop()
    sockets: list[_AudioSocket] = []
    both_connecting = threading.Barrier(2, timeout=1)

    def connect(url: str, **_: Any) -> closing[_AudioSocket]:
        socket = _AudioSocket(loop, slow_close=False)
        sockets.append(socket)
        both_connecting.wait()  # each thread found no socket
        return closing(socket)

    monkeypatch.setattr(websockets.sync.client, "connect", connect)
    avatar = WebSocketAvatarProvider("http://avatar.test")
    await avatar.start(b"png")

    feeds = (asyncio.to_thread(avatar.feed_audio, b"\x00\x00") for _ in range(2))
    fed = await asyncio.wait_for(asyncio.gather(*feeds), 1)
    await avatar.stop()

    assert fed == [[], []]
    assert len(sockets) == 2
    assert [socket.closed.is_set() for socket in sockets] == [True, True]


class _LostSocket(_AudioSocket):
    """An audio socket whose connection is lost: recv() fails, and only the
    first close() waits until ``may_close`` is set, as one thread's close
    can end after another's."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__(loop, slow_close=True)
        self._closes = 0

    def recv(self, timeout: float | None = None) -> bytes:
        raise ConnectionError("the connection is lost")

    def close(self) -> None:
        self._closes += 1
        if self._closes == 1:
            super().close()
        else:
            self.closed.set()


async def test_a_socket_opened_while_another_thread_closes_one_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A thread still closing a lost socket keeps the socket another thread
    opened meanwhile, which stop() then closes (RMK-2420): its close ended
    by setting the avatar's socket to none, and the new one stayed open."""
    _serve(monkeypatch, _answered, on="/start")
    loop = asyncio.get_running_loop()
    lost = _LostSocket(loop)
    sockets: list[_AudioSocket] = []

    def connect(url: str, **_: Any) -> closing[_AudioSocket]:
        socket = _AudioSocket(loop, slow_close=False) if sockets else lost
        sockets.append(socket)
        return closing(socket)

    monkeypatch.setattr(websockets.sync.client, "connect", connect)
    avatar = WebSocketAvatarProvider("http://avatar.test")
    await avatar.start(b"png")

    def feed() -> Any:
        return asyncio.wait_for(asyncio.to_thread(avatar.feed_audio, b"\x00\x00"), 1)

    closing_task = asyncio.create_task(feed())  # its close of the lost socket waits
    await asyncio.wait_for(lost.closing.wait(), 1)
    fed = [await feed(), await feed()]  # the first opens a socket, the second reuses it
    lost.may_close.set()
    fed.append(await closing_task)
    await avatar.stop()

    assert fed == [[], [], []]
    assert len(sockets) == 2
    assert [socket.closed.is_set() for socket in sockets] == [True, True]
