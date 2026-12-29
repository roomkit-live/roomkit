"""Tests for WebSocket event source."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Awaitable
from unittest.mock import AsyncMock, MagicMock

import pytest
from roomkit_providers.sources import websocket as ws_module
from roomkit_providers.sources.websocket import WebSocketSource
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK
from websockets.frames import Close

from roomkit import InboundMessage, RoomKit, TextContent
from roomkit.models.delivery import InboundResult
from roomkit.sources.base import SourceStatus
from tests.conference.test_conference_realtime import until
from tests.environment_proxies import set_proxy_environment


class _Waits:
    """The WebSocket module's asyncio with each wait before a reconnect, a
    wait on the source's stop, recorded: ended at once, or left to the stop
    when *endless*. The source is stopped at the *stop_at*-th; *waiting* is
    set once a wait has begun."""

    def __init__(self, *, stop_at: int | None = None, endless: bool = False) -> None:
        self.seconds: list[float] = []
        self.stop_at = stop_at
        self.endless = endless
        self.source: WebSocketSource | None = None
        self.waiting = asyncio.Event()

    def __getattr__(self, name: str) -> object:
        return getattr(asyncio, name)

    async def wait_for[T](self, waited: Awaitable[T], timeout: float) -> T:
        if getattr(waited, "__qualname__", "") != "Event.wait":
            return await asyncio.wait_for(waited, timeout)  # a read, not a wait
        self.seconds.append(timeout)
        self.waiting.set()
        if len(self.seconds) == self.stop_at and self.source is not None:
            await self.source.stop()
        return await asyncio.wait_for(waited, None if self.endless else 0)


class _Refused:
    """websockets' opening of a connection the server refuses."""

    async def __aenter__(self) -> None:
        raise ConnectionRefusedError("Connection refused")

    async def __aexit__(self, *exc: object) -> None:
        return None


class _ClosedCleanly:
    """websockets' opening of a connection the server accepts, then closes
    with 1000 (OK) before sending anything."""

    async def __aenter__(self) -> _ClosedCleanly:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def recv(self) -> str:
        raise ConnectionClosedOK(Close(1000, "bye"), Close(1000, "bye"), True)

    async def close(self) -> None:
        return None


# =============================================================================
# Test default_json_parser
# =============================================================================


class TestDefaultJsonParser:
    def test_parses_valid_json_message(self) -> None:
        from roomkit_providers.sources.websocket import default_json_parser

        parser = default_json_parser("test-channel")

        raw = json.dumps(
            {
                "sender_id": "user123",
                "text": "Hello world",
                "external_id": "msg-456",
                "metadata": {"key": "value"},
            }
        )

        msg = parser(raw)

        assert msg is not None
        assert msg.channel_id == "test-channel"
        assert msg.sender_id == "user123"
        assert isinstance(msg.content, TextContent)
        assert msg.content.body == "Hello world"
        assert msg.external_id == "msg-456"
        assert msg.metadata == {"key": "value"}

    def test_parses_minimal_message(self) -> None:
        from roomkit_providers.sources.websocket import default_json_parser

        parser = default_json_parser("ch1")
        raw = json.dumps({"sender_id": "user1"})

        msg = parser(raw)

        assert msg is not None
        assert msg.sender_id == "user1"
        assert msg.content.body == ""
        assert msg.external_id is None
        assert msg.metadata == {}

    def test_parses_bytes(self) -> None:
        from roomkit_providers.sources.websocket import default_json_parser

        parser = default_json_parser("ch1")
        raw = json.dumps({"sender_id": "user1", "text": "hello"}).encode("utf-8")

        msg = parser(raw)

        assert msg is not None
        assert msg.content.body == "hello"

    def test_returns_none_for_missing_sender_id(self) -> None:
        from roomkit_providers.sources.websocket import default_json_parser

        parser = default_json_parser("ch1")
        raw = json.dumps({"text": "no sender"})

        msg = parser(raw)

        assert msg is None

    def test_returns_none_for_invalid_json(self) -> None:
        from roomkit_providers.sources.websocket import default_json_parser

        parser = default_json_parser("ch1")

        msg = parser("not valid json {")

        assert msg is None

    def test_returns_none_for_non_dict(self) -> None:
        from roomkit_providers.sources.websocket import default_json_parser

        parser = default_json_parser("ch1")

        assert parser(json.dumps([1, 2, 3])) is None
        assert parser(json.dumps("string")) is None
        assert parser(json.dumps(123)) is None


# =============================================================================
# Test WebSocketSource initialization
# =============================================================================


class TestWebSocketSourceInit:
    def test_default_initialization(self) -> None:
        from roomkit_providers.sources.websocket import WebSocketSource

        source = WebSocketSource(
            url="wss://example.com/ws",
            channel_id="test",
        )

        assert source.name == "websocket:wss://example.com/ws"
        assert source.status == SourceStatus.STOPPED
        assert source._url == "wss://example.com/ws"
        assert source._channel_id == "test"

    def test_custom_parser(self) -> None:
        from roomkit_providers.sources.websocket import WebSocketSource

        def custom_parser(raw: str) -> InboundMessage | None:
            return InboundMessage(
                channel_id="custom",
                sender_id="custom-sender",
                content=TextContent(body=raw),
            )

        source = WebSocketSource(
            url="wss://example.com/ws",
            channel_id="test",
            parser=custom_parser,
        )

        # Test the parser is used
        msg = source._parser("hello")
        assert msg is not None
        assert msg.sender_id == "custom-sender"
        assert msg.content.body == "hello"

    def test_custom_headers(self) -> None:
        from roomkit_providers.sources.websocket import WebSocketSource

        source = WebSocketSource(
            url="wss://example.com/ws",
            channel_id="test",
            headers={"Authorization": "Bearer token123"},
        )

        assert source._headers == {"Authorization": "Bearer token123"}

    def test_all_options(self) -> None:
        from roomkit_providers.sources.websocket import WebSocketSource

        source = WebSocketSource(
            url="wss://example.com/ws",
            channel_id="test",
            headers={"X-Custom": "value"},
            subprotocols=["graphql-ws"],
            ping_interval=30.0,
            ping_timeout=10.0,
            close_timeout=5.0,
            max_size=1024 * 1024,
            origin="https://example.com",
        )

        assert source._subprotocols == ["graphql-ws"]
        assert source._ping_interval == 30.0
        assert source._ping_timeout == 10.0
        assert source._close_timeout == 5.0
        assert source._max_size == 1024 * 1024
        assert source._origin == "https://example.com"

    @pytest.mark.parametrize("cap", [0, -1.0, float("nan")], ids=["zero", "negative", "nan"])
    def test_a_backoff_cap_not_above_zero_is_refused(self, cap: float) -> None:
        """A source without a wait between attempts would reconnect in a
        busy loop (RMK-2389)."""
        with pytest.raises(ValueError, match="max_reconnect_backoff"):
            WebSocketSource("wss://example.com/ws", "ws", max_reconnect_backoff=cap)


# =============================================================================
# Test WebSocketSource with mocked websockets
# =============================================================================


class TestWebSocketSourceWithMock:
    @pytest.fixture
    def mock_websockets(self):
        """Create a mock websockets module."""
        import roomkit_providers.sources.websocket as ws_module

        original = ws_module.websockets
        mock = MagicMock()
        ws_module.websockets = mock
        yield mock
        ws_module.websockets = original

    async def test_connects_and_receives_messages(self, mock_websockets) -> None:
        from roomkit_providers.sources.websocket import WebSocketSource

        # Setup mock WebSocket
        mock_ws = AsyncMock()
        mock_ws.recv = AsyncMock(
            side_effect=[
                json.dumps({"sender_id": "user1", "text": "Hello"}),
                json.dumps({"sender_id": "user2", "text": "World"}),
                TimeoutError(),  # Triggers stop check
                asyncio.CancelledError(),  # Exit
            ]
        )
        mock_ws.close = AsyncMock()

        # Setup connect context manager
        mock_connect = MagicMock()
        mock_connect.__aenter__ = AsyncMock(return_value=mock_ws)
        mock_connect.__aexit__ = AsyncMock(return_value=None)
        mock_websockets.connect.return_value = mock_connect

        source = WebSocketSource(
            url="wss://example.com/ws",
            channel_id="test",
        )

        received: list[InboundMessage] = []

        async def emit(msg: InboundMessage):
            received.append(msg)
            from roomkit.models.delivery import InboundResult

            return InboundResult()

        # Run in background and stop after receiving messages
        task = asyncio.create_task(source.start(emit))

        # Wait for messages to be processed
        async with asyncio.timeout(2):
            while len(received) < 2:
                await asyncio.sleep(0.005)

        # Stop the source
        await source.stop()

        # Cancel the task if still running
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        # Verify messages were received
        assert len(received) == 2
        assert received[0].sender_id == "user1"
        assert received[0].content.body == "Hello"
        assert received[1].sender_id == "user2"
        assert received[1].content.body == "World"

    async def test_status_transitions(self, mock_websockets) -> None:
        from roomkit_providers.sources.websocket import WebSocketSource

        source = WebSocketSource(
            url="wss://example.com/ws",
            channel_id="test",
        )

        statuses: list[SourceStatus] = []
        statuses.append(source.status)  # Initial: STOPPED

        mock_ws = AsyncMock()
        mock_ws.recv = AsyncMock(side_effect=[asyncio.CancelledError()])
        mock_ws.close = AsyncMock()

        mock_connect = MagicMock()

        async def enter_connect(*args, **kwargs):
            statuses.append(source.status)  # Should be CONNECTING
            return mock_ws

        mock_connect.__aenter__ = enter_connect
        mock_connect.__aexit__ = AsyncMock(return_value=None)
        mock_websockets.connect.return_value = mock_connect

        async def emit(msg):
            from roomkit.models.delivery import InboundResult

            return InboundResult()

        with contextlib.suppress(asyncio.CancelledError):
            await source.start(emit)

        # Verify status transitions
        assert statuses[0] == SourceStatus.STOPPED
        assert statuses[1] == SourceStatus.CONNECTING

    async def test_skips_unparseable_messages(self, mock_websockets) -> None:
        from roomkit_providers.sources.websocket import WebSocketSource

        mock_ws = AsyncMock()
        mock_ws.recv = AsyncMock(
            side_effect=[
                "not json",  # Unparseable
                json.dumps({"no_sender": True}),  # Missing sender_id
                json.dumps({"sender_id": "user1", "text": "Valid"}),  # Valid
                asyncio.CancelledError(),
            ]
        )
        mock_ws.close = AsyncMock()

        mock_connect = MagicMock()
        mock_connect.__aenter__ = AsyncMock(return_value=mock_ws)
        mock_connect.__aexit__ = AsyncMock(return_value=None)
        mock_websockets.connect.return_value = mock_connect

        source = WebSocketSource(
            url="wss://example.com/ws",
            channel_id="test",
        )

        received: list[InboundMessage] = []

        async def emit(msg: InboundMessage):
            received.append(msg)
            from roomkit.models.delivery import InboundResult

            return InboundResult()

        with contextlib.suppress(asyncio.CancelledError):
            await source.start(emit)

        # Only the valid message should be received
        assert len(received) == 1
        assert received[0].sender_id == "user1"

    async def test_handles_connection_error(self, mock_websockets) -> None:
        from roomkit_providers.sources.websocket import WebSocketSource

        mock_connect = MagicMock()
        mock_connect.__aenter__ = AsyncMock(
            side_effect=ConnectionRefusedError("Connection refused")
        )
        mock_connect.__aexit__ = AsyncMock(return_value=None)
        mock_websockets.connect.return_value = mock_connect

        source = WebSocketSource(
            url="wss://example.com/ws",
            channel_id="test",
        )

        async def emit(msg):
            from roomkit.models.delivery import InboundResult

            return InboundResult()

        with pytest.raises(ConnectionRefusedError):
            await source.start(emit)

        assert source.status == SourceStatus.ERROR

    @pytest.mark.parametrize(
        ("cap", "expected"),
        [
            (30.0, [1.0, 2.0, 4.0, 1.0, 2.0]),
            (3.0, [1.0, 2.0, 3.0, 1.0, 2.0]),
            (0.25, [0.25] * 5),
        ],
        ids=["default-cap", "cap-3s", "cap-under-1s"],
    )
    async def test_each_refused_connection_doubles_the_wait_up_to_the_cap(
        self, cap: float, expected: list[float], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With reconnect, the wait before each new attempt doubles from a
        second, or from the cap when it is less, up to the cap (RMK-2389).
        An accepted connection starts the waits over, however it ends; a stop
        during a wait ends start() there, with no other attempt, the source
        stopped and its error gone (RMK-2408)."""
        waits = _Waits(stop_at=len(expected))
        monkeypatch.setattr(ws_module, "asyncio", waits)
        openings = iter([_Refused(), _Refused(), _Refused(), _ClosedCleanly(), _Refused()])
        monkeypatch.setattr(ws_module.websockets, "connect", lambda **_: next(openings))
        source = WebSocketSource(
            "ws://example.com/ws", "ws", reconnect=True, max_reconnect_backoff=cap
        )
        waits.source = source

        async def emit(message: InboundMessage) -> InboundResult:
            return InboundResult()

        await asyncio.wait_for(source.start(emit), 1)

        assert waits.seconds == expected
        assert source.status is SourceStatus.STOPPED
        assert (await source.healthcheck()).error is None  # the refusals' error went
        assert next(openings, None) is None

    @pytest.mark.parametrize("opening", ["opened", "failed"])
    async def test_a_stop_while_the_connection_opens_leaves_the_source_stopped(
        self, opening: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A stop that comes while the connection opens ends start() with
        the status STOPPED: not CONNECTED once it is open, and with no error
        when the opening then fails, without reconnect too (RMK-2408)."""
        source = WebSocketSource("ws://example.com/ws", "ws")
        seen: list[SourceStatus] = []
        source._watch_status(seen.append)

        class _StoppedWhileOpening(_ClosedCleanly):
            async def __aenter__(self) -> _ClosedCleanly:
                await source.stop()
                if opening == "failed":
                    raise TimeoutError("timed out during opening handshake")
                return self

        monkeypatch.setattr(ws_module.websockets, "connect", lambda **_: _StoppedWhileOpening())

        async def emit(message: InboundMessage) -> InboundResult:
            return InboundResult()

        await asyncio.wait_for(source.start(emit), 1)

        assert source.status is SourceStatus.STOPPED
        assert SourceStatus.CONNECTED not in seen

    async def test_send_method(self, mock_websockets) -> None:
        from roomkit_providers.sources.websocket import WebSocketSource

        source = WebSocketSource(
            url="wss://example.com/ws",
            channel_id="test",
        )

        # Manually set up the connected state for this unit test
        mock_ws = AsyncMock()
        mock_ws.send = AsyncMock()
        source._ws = mock_ws
        source._set_status(SourceStatus.CONNECTED)

        # Send a message
        await source.send("Hello server")
        mock_ws.send.assert_called_once_with("Hello server")

        # Send bytes
        await source.send(b"Binary data")
        mock_ws.send.assert_called_with(b"Binary data")

    async def test_send_raises_when_not_connected(self) -> None:
        from roomkit_providers.sources.websocket import WebSocketSource

        source = WebSocketSource(
            url="wss://example.com/ws",
            channel_id="test",
        )

        with pytest.raises(RuntimeError, match="not connected"):
            await source.send("Hello")


# =============================================================================
# Test WebSocketSource healthcheck
# =============================================================================


class TestWebSocketSourceHealth:
    async def test_healthcheck_tracks_messages(self) -> None:
        from roomkit_providers.sources.websocket import WebSocketSource

        source = WebSocketSource(
            url="wss://example.com/ws",
            channel_id="test",
        )

        # Initial health
        health = await source.healthcheck()
        assert health.status == SourceStatus.STOPPED
        assert health.messages_received == 0

        # Simulate receiving messages
        source._set_status(SourceStatus.CONNECTED)
        source._record_message()
        source._record_message()

        health = await source.healthcheck()
        assert health.status == SourceStatus.CONNECTED
        assert health.messages_received == 2
        assert health.connected_at is not None
        assert health.last_message_at is not None


# =============================================================================
# Test WebSocketSource import error handling
# =============================================================================


class TestWebSocketSourceImportError:
    async def test_raises_import_error_when_websockets_missing(self) -> None:
        import roomkit_providers.sources.websocket as ws_module
        from roomkit_providers.sources.websocket import WebSocketSource

        source = WebSocketSource(
            url="wss://example.com/ws",
            channel_id="test",
        )

        # Temporarily disable websockets
        original_has = ws_module.HAS_WEBSOCKETS
        ws_module.HAS_WEBSOCKETS = False

        try:

            async def emit(msg):
                from roomkit.models.delivery import InboundResult

                return InboundResult()

            with pytest.raises(ImportError, match="websockets is required"):
                await source.start(emit)
        finally:
            ws_module.HAS_WEBSOCKETS = original_has


# =============================================================================
# Integration test with RoomKit
# =============================================================================


class TestWebSocketSourceIntegration:
    @pytest.mark.parametrize("end", ["stop", "detach", "close"])
    async def test_an_end_during_the_reconnect_wait_connects_no_more(
        self, end: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A stop of an attached source, its detach or the kit's close while
        it waits to connect again ends it there, at once and stopped: no
        other attempt, and a stop is no failure for the kit to restart
        (RMK-2408)."""
        waits = _Waits(endless=True)
        monkeypatch.setattr(ws_module, "asyncio", waits)
        attempts: list[int] = []

        def connect(**_: object) -> _ClosedCleanly:
            attempts.append(len(attempts) + 1)
            return _ClosedCleanly()

        monkeypatch.setattr(ws_module.websockets, "connect", connect)
        kit = RoomKit()
        failures: list[object] = []

        @kit.on("source_error")
        async def on_error(event) -> None:
            failures.append(event)

        source = WebSocketSource("ws://example.com/ws", "ws", reconnect=True)
        try:
            await kit.attach_source("ws", source, restart_delay=0.01)
            # The server closes the connection: the source waits to connect again.
            await asyncio.wait_for(waits.waiting.wait(), 1)
            if end == "stop":
                await source.stop()
                # Its start() returns on its own: the kit lets it go.
                await until(lambda: "ws" not in kit.list_sources())
            elif end == "detach":
                await kit.detach_source("ws")
            else:
                await kit.close()
        finally:
            await kit.close()

        assert attempts == [1]
        assert failures == []
        assert source.status is SourceStatus.STOPPED
        assert "ws" not in kit.list_sources()

    async def test_attach_websocket_source_to_roomkit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import roomkit_providers.sources.websocket as ws_module
        from roomkit_providers.sources.websocket import WebSocketSource

        kit = RoomKit()
        source = WebSocketSource(
            url="wss://example.com/ws",
            channel_id="ws-channel",
        )

        # We can't actually connect without a real server,
        # but we can verify the attach/detach flow works

        # Patch websockets to avoid actual connection
        mock_ws = MagicMock()
        mock_connect = MagicMock()
        mock_connect.__aenter__ = AsyncMock(side_effect=asyncio.CancelledError())
        mock_connect.__aexit__ = AsyncMock(return_value=None)
        mock_ws.connect.return_value = mock_connect
        monkeypatch.setattr(ws_module, "websockets", mock_ws)

        await kit.attach_source("ws-channel", source, auto_restart=False)

        # Verify source is tracked
        assert "ws-channel" in kit._sources
        assert kit._sources["ws-channel"] is source

        # The task fails on its connection attempt
        await asyncio.wait({kit._source_tasks["ws-channel"]}, timeout=2)
        assert mock_connect.__aenter__.await_count == 1

        # Detach
        await kit.detach_source("ws-channel")

        assert "ws-channel" not in kit._sources
        await kit.close()


# =============================================================================
# Test WebSocketSource against a loopback server
# =============================================================================


@pytest.fixture
def no_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    """No proxy variable: the source reaches the loopback server itself."""
    set_proxy_environment(monkeypatch)


async def _emit_nothing(message: InboundMessage) -> InboundResult:
    return InboundResult()


@pytest.mark.usefixtures("no_proxy")
class TestWebSocketSourceOnTheWire:
    @pytest.mark.parametrize(
        ("code", "raised"),
        [(1000, ConnectionClosedOK), (1001, ConnectionClosedOK), (1011, ConnectionClosedError)],
        ids=["normal-closure", "going-away", "internal-error"],
    )
    async def test_a_close_without_reconnect_raises(
        self, code: int, raised: type[Exception]
    ) -> None:
        """Without reconnect, start() raises the close that ended the
        connection, a clean one (1000, 1001) as an error (1011), with the
        status ERROR: connecting again is the kit's restart (RMK-2408)."""

        async def close(connection: ServerConnection) -> None:
            await connection.close(code, "bye")

        async with serve(close, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            source = WebSocketSource(f"ws://127.0.0.1:{port}/", "ws")
            with pytest.raises(raised):
                await asyncio.wait_for(source.start(_emit_nothing), 1)

        assert source.status is SourceStatus.ERROR
        assert asyncio.all_tasks() == {asyncio.current_task()}  # nothing left running

    @pytest.mark.parametrize("stops", [1, 2], ids=["one-stop", "a-second-stop"])
    async def test_a_stop_while_the_connection_opens_ends_it_at_once(self, stops: int) -> None:
        """A stop while the opening handshake waits on a server that never
        answers ends start() at once, not at websockets' opening timeout
        (10 s), with the status STOPPED and the socket closed. A second stop
        while the first one cuts the opening, as a kit's detach after the
        integrator's own stop, is no error (RMK-2408)."""
        accepted = asyncio.Event()
        closed = asyncio.Event()

        async def never_answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            accepted.set()
            try:
                with contextlib.suppress(ConnectionError):
                    await reader.read()  # until the client closes its socket
            finally:
                closed.set()
                writer.close()

        server = await asyncio.start_server(never_answer, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        source = WebSocketSource(f"ws://127.0.0.1:{port}/", "ws")
        starting = asyncio.create_task(source.start(_emit_nothing))
        try:
            await asyncio.wait_for(accepted.wait(), 1)
            await source.stop()
            if stops == 2:
                await asyncio.sleep(0)  # the first stop's cut under way
                await source.stop()
            await asyncio.wait_for(asyncio.shield(starting), 0.5)
            await asyncio.wait_for(closed.wait(), 0.5)
        finally:
            starting.cancel()
            await asyncio.gather(starting, return_exceptions=True)
            server.close()
            await server.wait_closed()

        assert source.status is SourceStatus.STOPPED

    async def test_the_kit_tells_a_connection_before_its_failure(self) -> None:
        """A connection the server closes as soon as it is open is told
        source_connected, then source_error: the source says CONNECTED as
        its opening returns, before it reads (RMK-2408)."""
        kit = RoomKit()
        told: list[str] = []
        failed = asyncio.Event()

        @kit.on("source_connected")
        async def on_connected(event) -> None:
            told.append("source_connected")

        @kit.on("source_error")
        async def on_error(event) -> None:
            told.append("source_error")
            failed.set()

        async def close(connection: ServerConnection) -> None:
            await connection.close(1011, "boom")

        async with serve(close, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            source = WebSocketSource(f"ws://127.0.0.1:{port}/", "ws")
            try:
                await kit.attach_source("ws", source, restart_delay=0.01)
                await asyncio.wait_for(failed.wait(), 1)
            finally:
                await kit.close()

        assert told[:2] == ["source_connected", "source_error"]

    async def test_the_kit_restarts_a_source_whose_server_went_away(self) -> None:
        """Without reconnect, a server that goes away (1001, as it does when
        it restarts) is a source_error: the kit restarts the source, which
        connects to the server that came up in its place (RMK-2408)."""
        kit = RoomKit()
        connected: asyncio.Queue[object] = asyncio.Queue()
        errors: list[str] = []

        @kit.on("source_connected")
        async def on_connected(event) -> None:
            connected.put_nowait(event)

        @kit.on("source_error")
        async def on_error(event) -> None:
            errors.append(event.data["error"])

        async def hold(connection: ServerConnection) -> None:
            await connection.wait_closed()

        first = await serve(hold, "127.0.0.1", 0)
        port = first.sockets[0].getsockname()[1]
        servers = [first]
        try:
            source = WebSocketSource(f"ws://127.0.0.1:{port}/", "ws")
            await kit.attach_source("ws", source, restart_delay=0.01)
            await asyncio.wait_for(connected.get(), 1)
            first.close()  # its connections closed with 1001 (going away)
            await first.wait_closed()
            servers.append(await serve(hold, "127.0.0.1", port, reuse_address=True))
            await asyncio.wait_for(connected.get(), 1)

            assert len(servers[1].connections) == 1
        finally:
            await kit.close()
            for server in servers:
                server.close()
                await server.wait_closed()

        assert "1001 (going away)" in errors[0]
