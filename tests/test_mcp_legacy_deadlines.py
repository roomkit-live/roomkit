"""Dependency network deadlines remain distinct from RoomKit operation bounds."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpcore2
import httpx2
import pytest

from roomkit.tools import MCPToolProvider
from tests.mcp_legacy_peer import LegacySSEPeer, logged

sse = pytest.importorskip("mcp.client.sse")


@asynccontextmanager
async def stalled_tls() -> AsyncIterator[tuple[str, asyncio.Event]]:
    started = asyncio.Event()
    tasks: set[asyncio.Task[Any]] = set()

    async def hold(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            assert await reader.read(4096)  # An actual TLS ClientHello reached the peer.
            started.set()
            await reader.read()
        finally:
            writer.close()
            await writer.wait_closed()

    def accepted(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.create_task(hold(reader, writer))
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    server = await asyncio.start_server(accepted, "127.0.0.1", 0)
    try:
        port = server.sockets[0].getsockname()[1]
        yield f"https://127.0.0.1:{port}/mcp", started
    finally:
        server.close()
        await server.wait_closed()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def test_legacy_default_connect_timeout_includes_the_tls_handshake() -> None:
    async with stalled_tls() as (url, started):
        provider = MCPToolProvider(url, transport="sse", discover=False, connect_timeout=30)
        before = time.monotonic()
        with pytest.raises(httpx2.ConnectTimeout):
            await asyncio.wait_for(provider.__aenter__(), 8)
        elapsed = time.monotonic() - before
        assert started.is_set()
        assert 4.5 <= elapsed < 8
        assert not provider.connected


SHORT_READ = 0.2


class ReadBudget:
    """The deadlines the SDK hands its HTTP client, and a short read budget
    on the client connections a test arms.

    The client numbers its connections from 1 in the order it opens them: a
    legacy session's GET, then one per POST, as the peer closes each answer's
    connection. A read on an armed connection takes ``SHORT_READ``; any other
    keeps the SDK's 300 s, so no work that must succeed races the short
    budget. Arming takes effect from the connection's next read."""

    def __init__(self) -> None:
        self.observed: list[dict[str, float | None]] = []
        self.armed: set[int] = set()
        self.opened = 0


class BudgetedStream(httpcore2.AsyncNetworkStream):
    """A client connection whose reads take the short budget once armed."""

    def __init__(self, stream: httpcore2.AsyncNetworkStream, budget: ReadBudget) -> None:
        self._stream = stream
        self._budget = budget
        budget.opened += 1
        self._number = budget.opened

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        if self._number in self._budget.armed:
            timeout = SHORT_READ
        return await self._stream.read(max_bytes, timeout)

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        await self._stream.write(buffer, timeout)

    async def aclose(self) -> None:
        await self._stream.aclose()

    def get_extra_info(self, info: str) -> Any:
        return self._stream.get_extra_info(info)


@pytest.fixture
def read_budget(monkeypatch: pytest.MonkeyPatch) -> ReadBudget:
    budget = ReadBudget()
    original = httpx2.Timeout
    connect = httpcore2.AnyIOBackend.connect_tcp

    class Observed(original):
        def __init__(self, timeout: Any, **kwargs: Any) -> None:
            super().__init__(timeout, **kwargs)
            budget.observed.append(self.as_dict())

    async def budgeted(backend: Any, *args: Any, **kwargs: Any) -> BudgetedStream:
        return BudgetedStream(await connect(backend, *args, **kwargs), budget)

    signature = inspect.signature(sse.sse_client)
    assert signature.parameters["timeout"].default == 5
    assert signature.parameters["sse_read_timeout"].default == 300
    monkeypatch.setattr(httpx2, "Timeout", Observed)
    monkeypatch.setattr(httpcore2.AnyIOBackend, "connect_tcp", budgeted)
    return budget


class ReadPeer(LegacySSEPeer):
    def __init__(self, stage: str) -> None:
        super().__init__({"replies": []})
        self.stage = stage

    async def _get(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self.connections:
            await super()._get(reader, writer)
            return
        self.connections += 1
        self.get_opened.set()
        if self.stage == "endpoint":
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
            await writer.drain()
        try:
            await reader.read()
        finally:
            self.closed_connections += 1
            self.get_closed.set()


@pytest.mark.parametrize("stage", ["headers", "endpoint"])
async def test_legacy_read_timeout_at_opening_preserves_its_error_path_and_reentry(
    stage: str, read_budget: ReadBudget, caplog: pytest.LogCaptureFixture
) -> None:
    read_budget.armed.add(1)  # The first session's GET; the reentry keeps 300 s.
    async with ReadPeer(stage) as peer:
        provider = MCPToolProvider(peer.url, transport="sse", discover=False, connect_timeout=0.8)
        expected = httpx2.ReadTimeout if stage == "headers" else TimeoutError
        with pytest.raises(expected):
            await provider.__aenter__()
        if stage == "endpoint":
            assert any(
                record.exc_info and isinstance(record.exc_info[1], httpx2.ReadTimeout)
                for record in caplog.records
            )
        assert not provider.connected
        await asyncio.wait_for(peer.get_closed.wait(), 1)
        assert peer.targets == [("GET", "/mcp")]
        async with provider:
            assert provider.connected
        await asyncio.wait_for(peer.get_closed.wait(), 1)
        assert (peer.connections, peer.closed_connections) == (2, 2)
        assert read_budget.observed == [{"connect": 5, "read": 300, "write": 5, "pool": 5}] * 2
    assert peer.problems == []


class PostReadPeer(LegacySSEPeer):
    def __init__(self, stage: str) -> None:
        super().__init__({"replies": []})
        self.stage = stage
        self.post_held = asyncio.Event()

    async def _send(self, writer: asyncio.StreamWriter, status: int, body: bytes) -> None:
        if self.connections != 1:
            await super()._send(writer, status, body)
            return
        self.post_held.set()
        if self.stage == "body":
            writer.write(b"HTTP/1.1 202 Accepted\r\nContent-Length: 1\r\n\r\n")
            await writer.drain()
        # The answer stays held until the opening, bound expired, closes the GET.
        await self.get_closed.wait()


@pytest.mark.parametrize("stage", ["headers", "body"])
async def test_legacy_post_read_timeout_stops_the_writer_under_the_opening_bound(
    stage: str, read_budget: ReadBudget, caplog: pytest.LogCaptureFixture
) -> None:
    read_budget.armed.add(2)  # The initialize POST; the GET and the reentry keep 300 s.
    async with PostReadPeer(stage) as peer:
        provider = MCPToolProvider(peer.url, transport="sse", discover=False, connect_timeout=0.8)
        with pytest.raises(TimeoutError, match="within 0.8 s"):
            await provider.__aenter__()
        assert peer.post_held.is_set()
        assert not provider.connected
        assert any(
            record.message == "Error in post_writer" and logged(record, httpx2.ReadTimeout)
            for record in caplog.records
        )
        await asyncio.wait_for(peer.get_closed.wait(), 1)
        assert [item["method"] for item in peer.messages] == ["initialize"]
        assert peer.targets == [("GET", "/mcp"), ("POST", "/messages?session=1")]
        async with provider:
            assert provider.connected
        await asyncio.wait_for(peer.get_closed.wait(), 1)
        assert (peer.connections, peer.closed_connections) == (2, 2)
        assert read_budget.observed == [{"connect": 5, "read": 300, "write": 5, "pool": 5}] * 2
    assert peer.problems == []


class SlowPostPeer(LegacySSEPeer):
    def __init__(self) -> None:
        super().__init__({"replies": []})
        self.posts = 0
        self.initialized = asyncio.Event()

    async def _send(self, writer: asyncio.StreamWriter, status: int, body: bytes) -> None:
        self.posts += 1
        if self.posts == 1:
            await asyncio.sleep(5.1)
        else:
            self.initialized.set()
        await super()._send(writer, status, body)


async def test_legacy_post_response_can_take_longer_than_the_five_second_write_budget() -> None:
    async with SlowPostPeer() as peer:
        provider = MCPToolProvider(peer.url, transport="sse", discover=False, connect_timeout=30)
        before = time.monotonic()
        async with provider:
            assert provider.connected
            assert time.monotonic() - before >= 5
            await asyncio.wait_for(peer.initialized.wait(), 1)
        await asyncio.wait_for(peer.get_closed.wait(), 1)
        assert [item["method"] for item in peer.messages] == [
            "initialize",
            "notifications/initialized",
        ]
    assert peer.problems == []


class PacedHeadersPeer(LegacySSEPeer):
    """Sends its GET's headers in five fragments 50 ms apart, under the short
    budget, then lifts the budget before the endpoint: the handshake and the
    request that follow keep 300 s."""

    def __init__(self, spec: dict[str, Any], budget: ReadBudget) -> None:
        super().__init__(spec)
        self.budget = budget

    async def _get(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.connections += 1
        self._stream = writer
        for fragment in [
            b"HTTP/1.1 200 OK\r\n",
            b"Content-Type: text/event-stream\r\n",
            b"Cache-Control: no-cache\r\n",
            b"X-Accel-Buffering: no\r\n",
            b"\r\n",
        ]:
            await asyncio.sleep(0.05)
            writer.write(fragment)
            await writer.drain()
        self.budget.armed.discard(1)
        writer.write(f"event: endpoint\ndata: {self._endpoint()}\n\n".encode())
        await writer.drain()
        self.get_opened.set()
        try:
            await reader.read()
        finally:
            self.closed_connections += 1
            self.get_closed.set()


@pytest.mark.wallclock
async def test_read_budget_restarts_after_each_fragment_of_response_headers(
    read_budget: ReadBudget,
) -> None:
    read_budget.armed.add(1)  # The GET, until its peer lifts the budget.
    async with PacedHeadersPeer(
        {"replies": [{"method": "host/read", "result": {"ok": True}}]}, read_budget
    ) as peer:
        async with MCPToolProvider(
            peer.url, transport="sse", discover=False, connect_timeout=5
        ) as provider:
            assert provider.connected
            assert await provider.request("host/read", {}) == {"ok": True}
        await asyncio.wait_for(peer.get_closed.wait(), 1)
        assert read_budget.observed == [{"connect": 5, "read": 300, "write": 5, "pool": 5}]
    assert peer.problems == []


class IdlePeer(LegacySSEPeer):
    """Arms its first GET's short budget once it holds a request: the
    handshake before it keeps 300 s."""

    def __init__(self, spec: dict[str, Any], budget: ReadBudget) -> None:
        super().__init__(spec)
        self.budget = budget

    async def _post(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, headers: dict[str, str]
    ) -> None:
        await super()._post(reader, writer, headers)
        if self.messages[-1].get("method") != "host/held":
            return
        self.budget.armed.add(1)
        # The GET's pending read began unarmed: a comment ends it, the next is armed.
        assert self._stream is not None
        self._stream.write(b": idle\n\n")
        await self._stream.drain()


async def test_idle_connected_get_read_timeout_fails_a_pending_request_and_allows_reentry(
    read_budget: ReadBudget, caplog: pytest.LogCaptureFixture
) -> None:
    from mcp.shared.exceptions import MCPError

    peer = IdlePeer(
        {
            "replies": [
                {"method": "host/held", "hold": True},
                {"method": "host/read", "result": {"ok": True}},
            ]
        },
        read_budget,
    )
    async with peer:
        provider = MCPToolProvider(peer.url, transport="sse", discover=False)
        async with provider:
            with pytest.raises(MCPError, match="Connection closed"):
                await provider.request("host/held", {}, timeout=1)
            assert any(
                record.exc_info and isinstance(record.exc_info[1], httpx2.ReadTimeout)
                for record in caplog.records
            )
        await asyncio.wait_for(peer.get_closed.wait(), 1)
        async with provider:
            assert await provider.request("host/read", {}) == {"ok": True}
        await asyncio.wait_for(peer.get_closed.wait(), 1)
        assert (peer.connections, peer.closed_connections) == (2, 2)
        assert read_budget.observed == [{"connect": 5, "read": 300, "write": 5, "pool": 5}] * 2
    assert peer.problems == []


class PacedBodyPeer(LegacySSEPeer):
    """Sends five SSE comments 50 ms apart before its endpoint, under the
    short budget, then lifts the budget before the endpoint."""

    def __init__(self, spec: dict[str, Any], budget: ReadBudget) -> None:
        super().__init__(spec)
        self.budget = budget

    async def _get(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.connections += 1
        self._stream = writer
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
        await writer.drain()
        for _ in range(5):
            await asyncio.sleep(0.05)
            writer.write(b": keepalive\n\n")
            await writer.drain()
        self.budget.armed.discard(1)
        writer.write(f"event: endpoint\ndata: {self._endpoint()}\n\n".encode())
        await writer.drain()
        self.get_opened.set()
        try:
            await reader.read()
        finally:
            self.closed_connections += 1
            self.get_closed.set()


@pytest.mark.wallclock
async def test_read_budget_restarts_between_sse_chunks_before_the_endpoint(
    read_budget: ReadBudget,
) -> None:
    read_budget.armed.add(1)  # The GET, until its peer lifts the budget.
    peer = PacedBodyPeer(
        {"replies": [{"method": "host/read", "result": {"ok": True}}]}, read_budget
    )
    async with peer:
        async with MCPToolProvider(
            peer.url, transport="sse", discover=False, connect_timeout=5
        ) as provider:
            assert provider.connected
            assert await provider.request("host/read", {}) == {"ok": True}
        await asyncio.wait_for(peer.get_closed.wait(), 1)
        assert read_budget.observed == [{"connect": 5, "read": 300, "write": 5, "pool": 5}]
    assert peer.problems == []
