"""Tests for SSE event source."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator, Awaitable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import httpx2
import pytest
from roomkit_providers.sources import sse
from roomkit_providers.sources.sse import SSESource

from roomkit import InboundMessage, RoomKit, TextContent
from roomkit.models.delivery import InboundResult
from roomkit.sources.base import SourceStatus
from tests.conference.test_conference_realtime import until
from tests.environment_proxies import set_proxy_environment
from tests.voice_video_source_providers import refusing_url


@pytest.fixture
def no_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    """No proxy variable: the source reaches the loopback server itself."""
    set_proxy_environment(monkeypatch)


class _Waits:
    """The SSE module's asyncio with each wait before a reconnect recorded,
    not waited out: the waits are what the backoff is."""

    def __init__(self) -> None:
        self.seconds: list[float] = []

    def __getattr__(self, name: str) -> object:
        return getattr(asyncio, name)

    async def wait_for[T](self, waited: Awaitable[T], timeout: float) -> T:
        self.seconds.append(timeout)
        return await asyncio.wait_for(waited, 0)


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> _Waits:
    waits = _Waits()
    monkeypatch.setattr(sse, "asyncio", waits)
    return waits


# =============================================================================
# Test default_json_parser
# =============================================================================


class TestDefaultJsonParser:
    def test_parses_valid_message_event(self) -> None:
        from roomkit_providers.sources.sse import default_json_parser

        parser = default_json_parser("test-channel")

        data = json.dumps(
            {
                "sender_id": "user123",
                "text": "Hello world",
                "external_id": "msg-456",
                "metadata": {"key": "value"},
            }
        )

        msg = parser("message", data, "evt-1")

        assert msg is not None
        assert msg.channel_id == "test-channel"
        assert msg.sender_id == "user123"
        assert isinstance(msg.content, TextContent)
        assert msg.content.body == "Hello world"
        assert msg.external_id == "msg-456"
        assert msg.metadata == {"key": "value"}

    def test_parses_empty_event_type(self) -> None:
        from roomkit_providers.sources.sse import default_json_parser

        parser = default_json_parser("ch1")
        data = json.dumps({"sender_id": "user1", "text": "hello"})

        msg = parser("", data, None)

        assert msg is not None
        assert msg.sender_id == "user1"

    def test_parses_msg_event_type(self) -> None:
        from roomkit_providers.sources.sse import default_json_parser

        parser = default_json_parser("ch1")
        data = json.dumps({"sender_id": "user1"})

        msg = parser("msg", data, None)

        assert msg is not None

    def test_parses_chat_event_type(self) -> None:
        from roomkit_providers.sources.sse import default_json_parser

        parser = default_json_parser("ch1")
        data = json.dumps({"sender_id": "user1"})

        msg = parser("chat", data, None)

        assert msg is not None

    def test_skips_ping_event(self) -> None:
        from roomkit_providers.sources.sse import default_json_parser

        parser = default_json_parser("ch1")
        data = json.dumps({"sender_id": "user1"})

        msg = parser("ping", data, None)

        assert msg is None

    def test_skips_heartbeat_event(self) -> None:
        from roomkit_providers.sources.sse import default_json_parser

        parser = default_json_parser("ch1")
        data = json.dumps({"sender_id": "user1"})

        msg = parser("heartbeat", data, None)

        assert msg is None

    def test_parses_minimal_message(self) -> None:
        from roomkit_providers.sources.sse import default_json_parser

        parser = default_json_parser("ch1")
        data = json.dumps({"sender_id": "user1"})

        msg = parser("message", data, None)

        assert msg is not None
        assert msg.sender_id == "user1"
        assert msg.content.body == ""
        assert msg.external_id is None
        assert msg.metadata == {}

    def test_uses_event_id_as_fallback_external_id(self) -> None:
        from roomkit_providers.sources.sse import default_json_parser

        parser = default_json_parser("ch1")
        data = json.dumps({"sender_id": "user1"})

        msg = parser("message", data, "sse-event-123")

        assert msg is not None
        assert msg.external_id == "sse-event-123"

    def test_explicit_external_id_overrides_event_id(self) -> None:
        from roomkit_providers.sources.sse import default_json_parser

        parser = default_json_parser("ch1")
        data = json.dumps({"sender_id": "user1", "external_id": "custom-id"})

        msg = parser("message", data, "sse-event-123")

        assert msg is not None
        assert msg.external_id == "custom-id"

    def test_returns_none_for_missing_sender_id(self) -> None:
        from roomkit_providers.sources.sse import default_json_parser

        parser = default_json_parser("ch1")
        data = json.dumps({"text": "no sender"})

        msg = parser("message", data, None)

        assert msg is None

    def test_returns_none_for_invalid_json(self) -> None:
        from roomkit_providers.sources.sse import default_json_parser

        parser = default_json_parser("ch1")

        msg = parser("message", "not valid json {", None)

        assert msg is None

    def test_returns_none_for_non_dict(self) -> None:
        from roomkit_providers.sources.sse import default_json_parser

        parser = default_json_parser("ch1")

        assert parser("message", json.dumps([1, 2, 3]), None) is None
        assert parser("message", json.dumps("string"), None) is None
        assert parser("message", json.dumps(123), None) is None


# =============================================================================
# Test SSESource initialization
# =============================================================================


class TestSSESourceInit:
    def test_default_initialization(self) -> None:
        from roomkit_providers.sources.sse import SSESource

        source = SSESource(
            url="https://example.com/events",
            channel_id="test",
        )

        assert source.name == "sse:https://example.com/events"
        assert source.status == SourceStatus.STOPPED
        assert source._url == "https://example.com/events"
        assert source._channel_id == "test"
        assert source._timeout == 30.0
        assert source.last_event_id is None

    def test_custom_parser(self) -> None:
        from roomkit_providers.sources.sse import SSESource

        def custom_parser(event: str, data: str, event_id: str | None) -> InboundMessage | None:
            return InboundMessage(
                channel_id="custom",
                sender_id="custom-sender",
                content=TextContent(body=data),
            )

        source = SSESource(
            url="https://example.com/events",
            channel_id="test",
            parser=custom_parser,
        )

        # Test the parser is used
        msg = source._parser("message", "hello", None)
        assert msg is not None
        assert msg.sender_id == "custom-sender"
        assert msg.content.body == "hello"

    def test_custom_headers(self) -> None:
        from roomkit_providers.sources.sse import SSESource

        source = SSESource(
            url="https://example.com/events",
            channel_id="test",
            headers={"Authorization": "Bearer token123"},
        )

        assert source._headers == {"Authorization": "Bearer token123"}

    def test_all_options(self) -> None:
        from roomkit_providers.sources.sse import SSESource

        source = SSESource(
            url="https://example.com/events",
            channel_id="test",
            headers={"X-Custom": "value"},
            params={"filter": "all"},
            timeout=60.0,
            last_event_id="evt-100",
        )

        assert source._headers == {"X-Custom": "value"}
        assert source._params == {"filter": "all"}
        assert source._timeout == 60.0
        assert source.last_event_id == "evt-100"

    @pytest.mark.parametrize("cap", [0, -1.0, float("nan")], ids=["zero", "negative", "nan"])
    def test_a_backoff_cap_not_above_zero_is_refused(self, cap: float) -> None:
        """A source without a wait between attempts would reconnect in a
        busy loop (RMK-2389)."""
        with pytest.raises(ValueError, match="max_reconnect_backoff"):
            SSESource("https://example.com/events", "sse", max_reconnect_backoff=cap)


# =============================================================================
# Test the receive loop on events handed to it
# =============================================================================


class MockSSEEvent:
    """Mock SSE event for testing."""

    def __init__(self, event: str = "message", data: str = "", id: str | None = None):
        self.event = event
        self.data = data
        self.id = id
        self.retry: int | None = None


class TestSSESourceReceiveLoop:
    """Test the receive loop logic directly without full connection mocking."""

    async def test_receive_loop_processes_events(self) -> None:
        from roomkit_providers.sources.sse import SSESource

        source = SSESource(
            url="https://example.com/events",
            channel_id="test",
        )

        events = [
            MockSSEEvent("message", json.dumps({"sender_id": "user1", "text": "Hello"}), "1"),
            MockSSEEvent("message", json.dumps({"sender_id": "user2", "text": "World"}), "2"),
        ]

        received: list[InboundMessage] = []

        async def emit(msg: InboundMessage):
            received.append(msg)
            from roomkit.models.delivery import InboundResult

            return InboundResult()

        # Create mock event source
        async def mock_aiter():
            for event in events:
                yield event

        # Call receive loop directly
        await source._receive_loop(mock_aiter(), emit)

        assert len(received) == 2
        assert received[0].sender_id == "user1"
        assert received[0].content.body == "Hello"
        assert received[1].sender_id == "user2"
        assert received[1].content.body == "World"

    async def test_receive_loop_skips_unparseable(self) -> None:
        from roomkit_providers.sources.sse import SSESource

        source = SSESource(
            url="https://example.com/events",
            channel_id="test",
        )

        events = [
            MockSSEEvent("message", "not json"),  # Unparseable
            MockSSEEvent("message", json.dumps({"no_sender": True})),  # Missing sender
            MockSSEEvent("ping", json.dumps({"sender_id": "x"})),  # Wrong event type
            MockSSEEvent("message", json.dumps({"sender_id": "user1", "text": "Valid"})),  # Valid
        ]

        received: list[InboundMessage] = []

        async def emit(msg: InboundMessage):
            received.append(msg)
            from roomkit.models.delivery import InboundResult

            return InboundResult()

        async def mock_aiter():
            for event in events:
                yield event

        await source._receive_loop(mock_aiter(), emit)

        assert len(received) == 1
        assert received[0].sender_id == "user1"

    async def test_receive_loop_stops_when_signaled(self) -> None:
        from roomkit_providers.sources.sse import SSESource

        source = SSESource(
            url="https://example.com/events",
            channel_id="test",
        )

        events_processed = 0

        async def emit(msg):
            nonlocal events_processed
            events_processed += 1
            # Stop after first message
            if events_processed == 1:
                await source.stop()
            from roomkit.models.delivery import InboundResult

            return InboundResult()

        async def mock_aiter():
            for i in range(10):
                yield MockSSEEvent("message", json.dumps({"sender_id": f"u{i}"}))

        await source._receive_loop(mock_aiter(), emit)

        # Should have stopped after first message
        assert events_processed == 1


# =============================================================================
# Test SSESource against a server on loopback
# =============================================================================


@dataclass
class _EventStream:
    """A server's URL, and the ``Last-Event-ID`` each request to it carried."""

    url: str
    requests: list[dict[str, str]] = field(default_factory=list)

    @property
    def last_event_ids(self) -> list[str | None]:
        return [headers.get("last-event-id") for headers in self.requests]


@dataclass(frozen=True)
class _Answer:
    """A response other than an event stream's."""

    body: bytes
    status: bytes = b"200 OK"
    content_type: bytes = b"text/event-stream"


def _received_headers(head: str) -> dict[str, str]:
    """A request's headers by lowercase name; a header sent twice, in any
    case, reads as the comma-joined list HTTP takes it for."""
    headers: dict[str, str] = {}
    for line in head.split("\r\n")[1:]:
        name, _, value = line.partition(":")
        if line:
            key = name.strip().lower()
            headers[key] = ", ".join(filter(None, (headers.get(key), value.strip())))
    return headers


@asynccontextmanager
async def _event_stream(*answers: bytes | _Answer) -> AsyncIterator[_EventStream]:
    """A server on loopback that answers its n-th request with the n-th of
    *answers*, an event stream's body or an :class:`_Answer`, then closes.
    A request past the last answer gets none, until the client gives up."""
    stream = _EventStream("")
    left = [item if isinstance(item, _Answer) else _Answer(item) for item in answers]
    writers: list[asyncio.StreamWriter] = []

    async def answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        writers.append(writer)
        try:
            head = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1")
            stream.requests.append(_received_headers(head))
            if not left:
                await reader.read()  # b"" once the client closes
                return
            sent = left.pop(0)
            writer.write(
                b"HTTP/1.1 %s\r\nContent-Type: %s\r\n"
                b"Content-Length: %d\r\nConnection: close\r\n\r\n%s"
                % (sent.status, sent.content_type, len(sent.body), sent.body)
            )
            await writer.drain()
        finally:
            writer.close()

    server = await asyncio.start_server(answer, "127.0.0.1", 0)
    try:
        stream.url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/events"
        yield stream
    finally:
        for writer in writers:
            writer.close()
        server.close()
        await server.wait_closed()


def _event(event_id: str, text: str) -> bytes:
    return b'id: %s\ndata: {"sender_id": "u1", "text": "%s"}\n\n' % (
        event_id.encode(),
        text.encode(),
    )


def _chunk(data: bytes) -> bytes:
    return b"%x\r\n%s\r\n" % (len(data), data)


@dataclass
class _QuietStream:
    """A server's URL, how many requests it took, and whether the client
    closed the stream."""

    url: str
    requests: int = 0
    closed: asyncio.Event = field(default_factory=asyncio.Event)


@asynccontextmanager
async def _quiet_stream(*, heartbeats: bool) -> AsyncIterator[_QuietStream]:
    """A server on loopback that sends one event, then a comment every 10 ms
    (*heartbeats*) or nothing at all, and holds the stream open until the
    client closes it."""
    stream = _QuietStream("")
    writers: list[asyncio.StreamWriter] = []

    async def ping(writer: asyncio.StreamWriter) -> None:
        with contextlib.suppress(ConnectionError):
            while True:
                await asyncio.sleep(0.01)
                writer.write(_chunk(b": ping\n\n"))
                await writer.drain()

    async def answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        writers.append(writer)
        pinging: asyncio.Task[None] | None = None
        try:
            await reader.readuntil(b"\r\n\r\n")
            stream.requests += 1
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n" + _chunk(_event("e1", "hi"))
            )
            await writer.drain()
            if heartbeats:
                pinging = asyncio.create_task(ping(writer))
            await reader.read()  # b"" once the client closes
            stream.closed.set()
        finally:
            if pinging is not None:
                pinging.cancel()
                await asyncio.gather(pinging, return_exceptions=True)
            writer.close()

    server = await asyncio.start_server(answer, "127.0.0.1", 0)
    try:
        stream.url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/events"
        yield stream
    finally:
        for writer in writers:
            writer.close()
        server.close()
        await server.wait_closed()


@pytest.mark.usefixtures("no_proxy")
class TestSSESourceOnTheWire:
    """What an SSE server sends reaches the parser as the stream wrote it."""

    async def test_a_reconnect_resumes_from_the_last_event_id(self) -> None:
        received: list[str] = []
        seen: list[SourceStatus] = []
        first = b"retry: 1\n" + _event("e1", "first")
        async with _event_stream(first, _event("e2", "second")) as stream:
            source = SSESource(
                stream.url,
                channel_id="sse",
                reconnect=True,
                last_event_id="e0",
                max_reconnect_backoff=0.001,
            )
            source._watch_status(seen.append)

            async def emit(message: InboundMessage) -> InboundResult:
                received.append(message.content.body)
                if len(received) == 2:
                    await source.stop()
                return InboundResult()

            # The first stream ends after its event: the source connects
            # again once the millisecond its retry: asks has passed, no
            # shorter than its first backoff, capped at a millisecond here,
            # RECONNECTING meanwhile (RMK-2450).
            await asyncio.wait_for(source.start(emit), 1)

        assert received == ["first", "second"]
        assert stream.last_event_ids == ["e0", "e1"]
        assert source.last_event_id == "e2"
        assert seen == [
            SourceStatus.CONNECTING,
            SourceStatus.CONNECTED,
            SourceStatus.RECONNECTING,
            SourceStatus.CONNECTING,
            SourceStatus.CONNECTED,
        ]

    @pytest.mark.parametrize(
        "content_type",
        [b"text/event-stream", b"text/event-stream; charset=utf-8", b"Text/Event-Stream"],
        ids=["plain", "with-charset", "mixed-case"],
    )
    async def test_a_stream_is_read_and_its_end_leaves_the_source_stopped(
        self, content_type: bytes
    ) -> None:
        """A stream is read whatever its content type's parameters and case;
        without reconnect, start() returns once it ends: the source is no
        longer connected (RMK-2389)."""
        received: list[str] = []

        async def emit(message: InboundMessage) -> InboundResult:
            received.append(message.content.body)
            return InboundResult()

        async with _event_stream(_Answer(_event("e1", "hi"), content_type=content_type)) as stream:
            source = SSESource(stream.url, "sse")
            await asyncio.wait_for(source.start(emit), 1)

        assert received == ["hi"]
        assert source.status is SourceStatus.STOPPED

    async def test_comments_retry_and_multi_line_data(self) -> None:
        seen: list[tuple[str, str, str | None]] = []

        def parser(event: str, data: str, event_id: str | None) -> InboundMessage | None:
            seen.append((event, data, event_id))
            return None

        body = (
            b": a comment\nretry: 2500\nevent: chat\nid: 7\ndata: line one\ndata: line two\n\n"
            b"data: no id of its own\n\n"
        )
        async with _event_stream(body) as stream:
            await asyncio.wait_for(SSESource(stream.url, "sse", parser=parser).start(_emit), 1)

        assert seen == [("chat", "line one\nline two", "7"), ("message", "no id of its own", "7")]

    async def test_an_event_over_one_mebibyte_is_delivered(self) -> None:
        """httpx2 bounds an event at 1 MiB unless told otherwise; the source
        sets no bound, as with httpx-sse (RMK-2376)."""
        text = "x" * 2**20
        received: list[str] = []

        async def emit(message: InboundMessage) -> InboundResult:
            received.append(message.content.body)
            return InboundResult()

        async with _event_stream(_event("big", text)) as stream:
            await asyncio.wait_for(SSESource(stream.url, "sse").start(emit), 1)

        assert received == [text]

    @pytest.mark.parametrize(
        "names",
        [
            ("Accept", "Cache-Control", "Last-Event-ID"),
            ("accept", "cache-control", "last-event-id"),
        ],
        ids=["title-case", "lowercase"],
    )
    async def test_the_stream_is_asked_for_events_whatever_the_callers_headers(
        self, names: tuple[str, str, str]
    ) -> None:
        """The source's Accept, Cache-Control and Last-Event-ID replace the
        caller's, whatever their case: one of each is sent (RMK-2389)."""
        values = ("application/json", "max-age=60", "e9")
        headers = {**dict(zip(names, values, strict=True)), "X-Key": "k"}
        async with _event_stream(_event("e1", "hi")) as stream:
            source = SSESource(stream.url, "sse", headers=headers, last_event_id="e0")
            await asyncio.wait_for(source.start(_emit), 1)

        [sent] = stream.requests
        assert (sent["accept"], sent["cache-control"], sent["last-event-id"], sent["x-key"]) == (
            "text/event-stream",
            "no-store",
            "e0",
            "k",
        )

    @pytest.mark.parametrize("reconnect", [True, False], ids=["reconnect", "once"])
    @pytest.mark.parametrize("heartbeats", [True, False], ids=["heartbeats", "silent"])
    async def test_stop_ends_start_on_a_quiet_stream(
        self, heartbeats: bool, reconnect: bool
    ) -> None:
        """stop() closes the connection: start() returns however quiet the
        stream, with no error, and connects no more."""
        seen: list[SourceStatus] = []
        first = asyncio.Event()

        async def emit(message: InboundMessage) -> InboundResult:
            first.set()
            return InboundResult()

        async with _quiet_stream(heartbeats=heartbeats) as stream:
            source = SSESource(stream.url, "sse", reconnect=reconnect)
            source._watch_status(seen.append)
            starting = asyncio.create_task(source.start(emit))
            try:
                await asyncio.wait_for(first.wait(), 1)
                await source.stop()
                await asyncio.wait_for(starting, 1)
                await asyncio.wait_for(stream.closed.wait(), 1)
            finally:
                starting.cancel()
                await asyncio.gather(starting, return_exceptions=True)

        assert seen == [SourceStatus.CONNECTING, SourceStatus.CONNECTED]
        assert source.status is SourceStatus.STOPPED
        assert stream.requests == 1

    async def test_stop_ends_the_wait_before_a_reconnect(self) -> None:
        """A stop while the source waits to connect again ends start() at
        once, without another attempt."""
        seen: list[SourceStatus] = []
        failed = asyncio.Event()

        def watch(status: SourceStatus) -> None:
            seen.append(status)
            if status is SourceStatus.ERROR:
                failed.set()

        with refusing_url() as url:
            source = SSESource(f"{url}/events", "sse", reconnect=True)
            source._watch_status(watch)
            starting = asyncio.create_task(source.start(_emit))
            try:
                await asyncio.wait_for(failed.wait(), 1)
                await source.stop()
                # Well within the first wait, which is a second long.
                await asyncio.wait_for(starting, 0.5)
            finally:
                starting.cancel()
                await asyncio.gather(starting, return_exceptions=True)

        assert seen == [SourceStatus.CONNECTING, SourceStatus.ERROR]
        assert source.status is SourceStatus.STOPPED

    @pytest.mark.parametrize(
        ("cap", "expected"),
        [
            (30.0, [1.0, 2.0, 4.0, 1.0, 2.0]),
            (3.0, [1.0, 2.0, 3.0, 1.0, 2.0]),
            (0.25, [0.25] * 5),
        ],
        ids=["default-cap", "cap-3s", "cap-under-1s"],
    )
    async def test_each_refused_answer_doubles_the_wait_and_is_no_connection(
        self, waits: _Waits, cap: float, expected: list[float]
    ) -> None:
        """An answer that is no event stream fails its attempt: the wait
        before the next doubles, up to ``max_reconnect_backoff`` from the
        first, and the kit hears of no connection (RMK-2389). An accepted
        stream is one; an event in it starts the waits over, and its end
        is waited too (RMK-2450)."""
        busy = _Answer(b"busy", status=b"503 Service Unavailable", content_type=b"text/plain")
        json_answer = _Answer(b"{}", content_type=b"application/json")
        texts: list[str] = []
        connected: list[str | None] = []
        both = asyncio.Event()

        def both_streams_read() -> None:
            if texts == ["first", "second"] and len(connected) >= 2:
                both.set()

        def parser(event: str, data: str, event_id: str | None) -> InboundMessage | None:
            texts.append(json.loads(data)["text"])
            both_streams_read()
            return None

        kit = RoomKit()

        @kit.on("source_connected")
        async def record(event) -> None:
            connected.append(event.channel_id)
            both_streams_read()

        answers = (busy, json_answer, busy, _event("e1", "first"), busy, _event("e2", "second"))
        async with _event_stream(*answers) as stream:
            source = SSESource(
                stream.url, "sse", parser=parser, reconnect=True, max_reconnect_backoff=cap
            )
            # The source stops before its server: a reconnection never races
            # the server's close.
            try:
                await kit.attach_source("sse", source, auto_restart=False)
                await asyncio.wait_for(both.wait(), 1)
            finally:
                await kit.close()

        # The second stream's end may be waited before the close, or not.
        assert waits.seconds[:5] == expected
        assert connected == ["sse", "sse"]

    async def test_a_stream_that_ends_is_waited_before_the_next(self, waits: _Waits) -> None:
        """A stream the server ends is waited before the next request, as a
        browser's EventSource waits: the stream's ``retry:`` once one was
        sent, no shorter than the first backoff, else the backoff, which
        only an event starts over; a ``retry:`` past what a float holds is
        none. A server that ends each stream at once is not asked again in
        a tight loop, even one asking for ``retry: 0``; each end is the end
        of a connection to the kit (RMK-2450)."""
        texts: list[str] = []
        events: list[str] = []

        def parser(event: str, data: str, event_id: str | None) -> InboundMessage | None:
            texts.append(json.loads(data)["text"])
            return None

        kit = RoomKit()
        for name in ("source_connected", "source_disconnected"):

            @kit.on(name)
            async def record(event) -> None:
                events.append(event.type.removeprefix("source_"))

        answers = (
            b"",  # an empty stream: no event, the backoff doubles
            b"",
            _event("e1", "first"),  # an event: the backoff starts over
            b"retry: 2500\n" + _event("e2", "second"),  # the server's wait from now on
            b"",
            b"retry: " + b"9" * 400 + b"\n" + _event("e3", "third"),  # 2.5 s still
            b"retry: 0\n" + _event("e4", "fourth"),  # the first backoff at least
            _event("e5", "fifth"),
        )
        async with _event_stream(*answers) as stream:
            source = SSESource(stream.url, "sse", parser=parser, reconnect=True)
            try:
                await kit.attach_source("sse", source, auto_restart=False)
                await until(lambda: len(texts) == 5 and events.count("connected") == 8)
            finally:
                await kit.close()

        assert texts == ["first", "second", "third", "fourth", "fifth"]
        # The last stream's end may be waited before the close, or not.
        assert waits.seconds[:7] == [1.0, 2.0, 1.0, 2.5, 2.5, 2.5, 1.0]
        assert len(stream.requests) >= 8
        assert events == ["connected", "disconnected"] * 8


async def _emit(message: InboundMessage) -> InboundResult:
    return InboundResult()


@pytest.mark.usefixtures("no_proxy")
class TestSSESourceErrorHandling:
    """Without reconnect, start() raises httpx2's error and the status says so."""

    async def test_a_refused_connection_raises_httpx2s_connect_error(self) -> None:
        with refusing_url() as url:
            source = SSESource(f"{url}/events", channel_id="test")
            with pytest.raises(httpx2.ConnectError):
                await source.start(_emit)

        assert source.status == SourceStatus.ERROR

    @pytest.mark.parametrize(
        ("answer", "refusal"),
        [
            (
                _Answer(b"{}", content_type=b"application/json"),
                "content type 'text/event-stream', got 'application/json'",
            ),
            # A stream is read off a 200 alone (RMK-2389), its status told first.
            (_Answer(_event("e1", "hi"), status=b"503 Service Unavailable"), "200, got 503"),
            (_Answer(b"{}", b"401 Unauthorized", b"application/json"), "200, got 401"),
        ],
        ids=["json", "503-stream", "401-json"],
    )
    async def test_a_response_that_is_no_event_stream_raises_httpx2s_sse_error(
        self, answer: _Answer, refusal: str
    ) -> None:
        received: list[InboundMessage] = []

        async def emit(message: InboundMessage) -> InboundResult:
            received.append(message)
            return InboundResult()

        async with _event_stream(answer) as stream:
            source = SSESource(stream.url, channel_id="test")
            with pytest.raises(httpx2.SSEError, match=refusal):
                await source.start(emit)

        assert source.status == SourceStatus.ERROR
        assert received == []


# =============================================================================
# Test SSESource healthcheck
# =============================================================================


class TestSSESourceHealth:
    async def test_healthcheck_tracks_messages(self) -> None:
        from roomkit_providers.sources.sse import SSESource

        source = SSESource(
            url="https://example.com/events",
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
# Integration test with RoomKit
# =============================================================================


@pytest.mark.usefixtures("no_proxy")
class TestSSESourceIntegration:
    async def test_attach_sse_source_to_roomkit(self) -> None:
        kit = RoomKit()
        with refusing_url() as url:
            source = SSESource(f"{url}/events", channel_id="sse-channel")
            await kit.attach_source("sse-channel", source, auto_restart=False)

            # Verify source is tracked
            assert kit._sources["sse-channel"] is source

            # Wait for its task to fail on connecting
            async with asyncio.timeout(1):
                while source.status is not SourceStatus.ERROR:
                    await asyncio.sleep(0.005)

            await kit.detach_source("sse-channel")

        assert "sse-channel" not in kit._sources
        await kit.close()

    @pytest.mark.parametrize("end", ["detach", "close"])
    async def test_detach_or_close_ends_a_live_stream(self, end: str) -> None:
        seen = asyncio.Event()

        def parser(event: str, data: str, event_id: str | None) -> InboundMessage | None:
            seen.set()
            return None

        kit = RoomKit()
        async with _quiet_stream(heartbeats=False) as stream:
            source = SSESource(stream.url, "sse-channel", parser=parser, reconnect=True)
            await kit.attach_source("sse-channel", source)
            await asyncio.wait_for(seen.wait(), 1)
            if end == "detach":
                await asyncio.wait_for(kit.detach_source("sse-channel"), 1)
            await asyncio.wait_for(kit.close(), 1)
            await asyncio.wait_for(stream.closed.wait(), 1)

        assert "sse-channel" not in kit._sources
        assert source.status is SourceStatus.STOPPED
        assert stream.requests == 1
