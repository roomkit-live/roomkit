"""Tests for FastRTCRealtimeTransport."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("roomkit.webrtc", reason="roomkit[fastrtc] transport deps not installed")

from roomkit.voice.base import VoiceSession


def _make_session(
    session_id: str = "session-1",
    room_id: str = "room-1",
    participant_id: str = "user-1",
    channel_id: str = "voice",
) -> VoiceSession:
    return VoiceSession(
        id=session_id,
        room_id=room_id,
        participant_id=participant_id,
        channel_id=channel_id,
    )


@pytest.fixture
def transport():
    # Patch numpy import inside the module so we don't need it installed
    from roomkit.voice.realtime.fastrtc_transport import FastRTCRealtimeTransport

    return FastRTCRealtimeTransport(
        input_sample_rate=16000, output_sample_rate=24000, audio_transport="datachannel"
    )


@pytest.fixture
def handler(transport):
    """Create a _PassthroughHandler with mocked numpy."""
    from roomkit.voice.realtime.fastrtc_transport import _PassthroughHandler

    with patch("roomkit.voice.realtime.fastrtc_transport.asyncio"):
        pass  # Just ensure import works

    return _PassthroughHandler(
        transport,
        input_sample_rate=16000,
        output_sample_rate=24000,
    )


class TestFastRTCRealtimeTransport:
    async def test_name(self, transport) -> None:
        assert transport.name == "FastRTCRealtimeTransport"

    async def test_accept_maps_session_to_webrtc_id(self, transport) -> None:
        session = _make_session()
        webrtc_id = "webrtc-123"

        await transport.accept(session, webrtc_id)

        assert transport._sessions[session.id] is session
        assert transport._session_handlers[session.id] == webrtc_id
        assert transport._webrtc_sessions[webrtc_id] is session

    async def test_send_audio_calls_send_audio_direct(self, transport, handler) -> None:
        session = _make_session()
        webrtc_id = "webrtc-123"

        # Register handler and accept session
        transport._register_handler(webrtc_id, handler)
        await transport.accept(session, webrtc_id)

        audio_data = b"\x00\x01" * 100

        # send_audio now goes through send_audio_direct (bypasses emit queue)
        with patch.object(handler, "send_audio_direct") as mock_send:
            await transport.send_audio(session, audio_data)
            mock_send.assert_called_once_with(audio_data)

    async def test_send_audio_no_handler_noop(self, transport) -> None:
        """send_audio with no handler registered should not raise."""
        session = _make_session()
        await transport.accept(session, "webrtc-missing")
        # Should not raise
        await transport.send_audio(session, b"\x00\x01")

    async def test_send_message_via_data_channel(self, transport, handler) -> None:
        session = _make_session()
        webrtc_id = "webrtc-123"

        # Set up a mock data channel via property patch (channel is read-only)
        mock_channel = MagicMock()
        mock_channel.readyState = "open"
        mock_channel.send = MagicMock()

        transport._register_handler(webrtc_id, handler)
        await transport.accept(session, webrtc_id)

        message = {"type": "transcription", "text": "hello"}
        with patch.object(
            type(handler), "channel", new_callable=lambda: property(lambda self: mock_channel)
        ):
            await transport.send_message(session, message)

        mock_channel.send.assert_called_once()
        sent_data = mock_channel.send.call_args[0][0]
        assert json.loads(sent_data) == message

    async def test_send_message_no_channel_noop(self, transport, handler) -> None:
        """send_message with no data channel should not raise."""
        session = _make_session()
        webrtc_id = "webrtc-123"

        # channel property returns None by default when no WebRTC connection
        transport._register_handler(webrtc_id, handler)
        await transport.accept(session, webrtc_id)

        # Patch channel to return None
        with patch.object(
            type(handler), "channel", new_callable=lambda: property(lambda self: None)
        ):
            # Should not raise
            await transport.send_message(session, {"type": "test"})

    async def test_send_message_closed_channel_noop(self, transport, handler) -> None:
        """A channel that isn't 'open' must be skipped, not raise InvalidStateError.

        aiortc's RTCDataChannel.send raises when readyState != 'open'; the peer can
        close the channel while provider audio/transcription is still flowing.
        """
        session = _make_session()
        webrtc_id = "webrtc-123"

        mock_channel = MagicMock()
        mock_channel.readyState = "closed"
        mock_channel.send = MagicMock()

        transport._register_handler(webrtc_id, handler)
        await transport.accept(session, webrtc_id)

        with patch.object(
            type(handler), "channel", new_callable=lambda: property(lambda self: mock_channel)
        ):
            # Should not raise, and must not send on a non-open channel.
            await transport.send_message(session, {"type": "test"})

        mock_channel.send.assert_not_called()

    async def test_receive_fires_audio_callbacks(self, transport, handler) -> None:
        import numpy as np

        session = _make_session()
        webrtc_id = "webrtc-123"

        received: list[tuple[str, bytes]] = []

        def audio_cb(sess: VoiceSession, audio: bytes) -> None:
            received.append((sess.id, audio))

        transport.on_audio_received(audio_cb)
        transport._register_handler(webrtc_id, handler)
        handler._webrtc_id = webrtc_id
        await transport.accept(session, webrtc_id)

        # Simulate receiving a frame
        audio_array = np.array([100, -200, 300], dtype=np.int16)
        frame = (16000, audio_array)
        await handler.receive(frame)

        assert len(received) == 1
        assert received[0][0] == session.id
        assert received[0][1] == audio_array.tobytes()

    async def test_receive_before_session_bound_is_noop(self, transport, handler) -> None:
        """receive() before a session is accepted should be a no-op."""
        import numpy as np

        webrtc_id = "webrtc-123"
        transport._register_handler(webrtc_id, handler)
        handler._webrtc_id = webrtc_id

        received: list[tuple[str, bytes]] = []
        transport.on_audio_received(lambda s, a: received.append((s.id, a)))

        audio_array = np.array([100], dtype=np.int16)
        await handler.receive((16000, audio_array))

        # No session bound, so no callback fired
        assert len(received) == 0

    async def test_disconnect_cleans_up(self, transport, handler) -> None:
        session = _make_session()
        webrtc_id = "webrtc-123"

        transport._register_handler(webrtc_id, handler)
        await transport.accept(session, webrtc_id)

        await transport.disconnect(session)

        # Session mappings removed
        assert session.id not in transport._sessions
        assert session.id not in transport._session_handlers

        assert handler._playback._closed.is_set()

    async def test_on_client_connected_callback(self, transport) -> None:
        connected_ids: list[str] = []

        transport.on_client_connected(lambda wid: connected_ids.append(wid))

        # Simulate handler registration (which happens during start_up)
        handler = MagicMock()
        transport._register_handler("webrtc-abc", handler)

        assert connected_ids == ["webrtc-abc"]

    async def test_on_client_connected_async_callback(self, transport) -> None:
        connected_ids: list[str] = []

        async def on_connected(wid: str) -> None:
            connected_ids.append(wid)

        transport.on_client_connected(on_connected)

        handler = MagicMock()
        transport._register_handler("webrtc-def", handler)

        # Allow the ensure_future to run
        await asyncio.sleep(0.01)

        assert connected_ids == ["webrtc-def"]

    async def test_multiple_sessions(self, transport) -> None:
        """Multiple WebRTC connections should coexist independently."""
        from roomkit.voice.realtime.fastrtc_transport import _PassthroughHandler

        session1 = _make_session("session-1")
        session2 = _make_session("session-2", participant_id="user-2")

        handler1 = _PassthroughHandler(
            transport, input_sample_rate=16000, output_sample_rate=24000
        )
        handler2 = _PassthroughHandler(
            transport, input_sample_rate=16000, output_sample_rate=24000
        )

        transport._register_handler("webrtc-1", handler1)
        transport._register_handler("webrtc-2", handler2)
        await transport.accept(session1, "webrtc-1")
        await transport.accept(session2, "webrtc-2")

        # Send audio to each — now goes through send_audio_direct
        with (
            patch.object(handler1, "send_audio_direct") as mock1,
            patch.object(handler2, "send_audio_direct") as mock2,
        ):
            await transport.send_audio(session1, b"audio-1")
            await transport.send_audio(session2, b"audio-2")
            mock1.assert_called_once_with(b"audio-1")
            mock2.assert_called_once_with(b"audio-2")

        # Disconnect one doesn't affect the other
        await transport.disconnect(session1)
        assert session1.id not in transport._sessions
        assert session2.id in transport._sessions

    async def test_close_disconnects_all(self, transport) -> None:
        from roomkit.voice.realtime.fastrtc_transport import _PassthroughHandler

        session1 = _make_session("session-1")
        session2 = _make_session("session-2")

        handler1 = _PassthroughHandler(
            transport, input_sample_rate=16000, output_sample_rate=24000
        )
        handler2 = _PassthroughHandler(
            transport, input_sample_rate=16000, output_sample_rate=24000
        )

        transport._register_handler("webrtc-1", handler1)
        transport._register_handler("webrtc-2", handler2)
        await transport.accept(session1, "webrtc-1")
        await transport.accept(session2, "webrtc-2")

        await transport.close()

        assert len(transport._sessions) == 0
        assert len(transport._session_handlers) == 0

    async def test_unregister_handler_fires_disconnect_callbacks(self, transport) -> None:
        session = _make_session()
        webrtc_id = "webrtc-123"

        disconnected: list[str] = []

        async def on_disconnect(sess: VoiceSession) -> None:
            disconnected.append(sess.id)

        transport.on_client_disconnected(on_disconnect)

        handler = MagicMock()
        transport._register_handler(webrtc_id, handler)
        await transport.accept(session, webrtc_id)

        # Simulate handler shutdown (unregister)
        transport._unregister_handler(webrtc_id)

        # Allow ensure_future to run
        await asyncio.sleep(0.01)

        assert disconnected == [session.id]

    async def test_get_session_returns_none_for_unknown(self, transport) -> None:
        assert transport._get_session("unknown") is None
        assert transport._get_session(None) is None

    async def test_handler_copy(self, handler) -> None:
        """copy() should create a new handler with same config."""
        copied = handler.copy()

        assert copied is not handler
        assert copied.input_sample_rate == handler.input_sample_rate
        assert copied.output_sample_rate == handler.output_sample_rate
        assert copied._transport is handler._transport
        assert copied._session is None
        assert copied._webrtc_id is None

    async def test_handler_emit_timeout_returns_none(self, handler) -> None:
        """emit() should return None on timeout (empty queue)."""
        result = await handler.emit()
        assert result is None

    async def test_handler_emit_always_returns_none(self, handler) -> None:
        """emit() is a no-op that always returns None (audio sent via send_audio_direct)."""
        result = await handler.emit()
        assert result is None

    async def test_handler_shutdown_unregisters(self, transport, handler) -> None:
        webrtc_id = "webrtc-123"
        transport._register_handler(webrtc_id, handler)
        handler._webrtc_id = webrtc_id

        assert webrtc_id in transport._handlers

        handler.shutdown()

        assert webrtc_id not in transport._handlers


class TestMountConcurrencyLimit:
    """``mount_fastrtc_realtime`` must forward ``concurrency_limit`` to Stream."""

    def _mount(self, transport, **kwargs):
        from roomkit.voice.realtime import fastrtc_transport as mod

        app = MagicMock()
        with patch("roomkit.webrtc.Stream") as mock_stream:
            mod.mount_fastrtc_realtime(app, transport, **kwargs)
        return mock_stream

    async def test_concurrency_limit_forwarded(self, transport) -> None:
        mock_stream = self._mount(transport, concurrency_limit=10)
        _, kwargs = mock_stream.call_args
        assert kwargs["concurrency_limit"] == 10

    async def test_concurrency_limit_defaults_to_none(self, transport) -> None:
        # None preserves FastRTC's own default (a cap of 1).
        mock_stream = self._mount(transport)
        _, kwargs = mock_stream.call_args
        assert kwargs["concurrency_limit"] is None


class TestNegotiatedAudioRates:
    @pytest.mark.parametrize(
        ("capture_rate", "playback_rate"), [(24000, 24000), (16000, 24000), (48000, 16000)]
    )
    async def test_capture_and_playback_are_resampled_independently(
        self, capture_rate: int, playback_rate: int
    ) -> None:
        import asyncio
        from types import SimpleNamespace

        from roomkit import RealtimeVoiceChannel, RoomKit
        from roomkit.voice.realtime.fastrtc_transport import FastRTCRealtimeTransport
        from roomkit.voice.realtime.mock import MockRealtimeProvider

        provider = MockRealtimeProvider()
        transport = FastRTCRealtimeTransport(
            input_sample_rate=capture_rate,
            output_sample_rate=playback_rate,
            audio_transport="datachannel",
        )
        sent: list[bytes] = []
        transport._handlers["rtc"] = SimpleNamespace(  # type: ignore[assignment]
            channel=None,
            send_audio_direct=sent.append,
            _session_bound=asyncio.Event(),
            _playback=MagicMock(),
        )
        channel = RealtimeVoiceChannel(
            "rt",
            provider=provider,
            transport=transport,
            input_sample_rate=16000,
            output_sample_rate=24000,
        )
        kit = RoomKit()
        kit.register_channel(channel)
        await kit.create_room(room_id="r")
        await kit.attach_channel("r", "rt")
        try:
            session = await channel.start_session("r", "user", "rtc")
            assert session.metadata["transport_sample_rate"] == capture_rate
            assert session.metadata["transport_output_sample_rate"] == playback_rate
            # Two 20 ms chunks cover the sinc's lookahead.
            for _ in range(2):
                await transport._fire_audio_callbacks(session, b"\x01\x00" * (capture_rate // 50))
            await asyncio.gather(*list(channel._scheduled_tasks))
            assert provider.sent_audio
            assert all(len(audio) == 640 for _, audio in provider.sent_audio)

            await provider.simulate_response_start(session)
            for _ in range(2):
                await provider.simulate_audio(session, b"\x01\x00" * 480)
            await provider.simulate_response_end(session)
            await channel.wait_idle("r", timeout=2)
            # 40 ms at the playback rate. A converted response also ends with
            # the sinc's flushed tail, the kernel's reach: under 2 ms.
            sent_ms = sum(map(len, sent)) * 1000 / (playback_rate * 2)
            assert 40 <= sent_ms < 42
            await channel.end_session(session)
            assert not channel._session_transport_output_rates
        finally:
            await kit.close()


async def test_shared_channels_release_callbacks_without_closing_neighbors(transport):
    from roomkit.channels.realtime_voice import RealtimeVoiceChannel
    from roomkit.voice.realtime.mock import MockRealtimeProvider

    neighbor_provider = MockRealtimeProvider()
    neighbor = RealtimeVoiceChannel(
        "neighbor",
        provider=neighbor_provider,
        transport=transport,
        owns_transport=False,
    )
    session = await neighbor.start_session("room", "neighbor", connection="neighbor")
    baseline = (len(transport._audio_callbacks), len(transport._disconnect_callbacks))
    for i in range(25):
        channel = RealtimeVoiceChannel(
            f"call-{i}",
            provider=MockRealtimeProvider(),
            transport=transport,
            owns_transport=False,
        )
        await channel.start_session("room", "caller", connection=f"rtc-{i}")
        await channel.close()
        await channel.close()
        assert (len(transport._audio_callbacks), len(transport._disconnect_callbacks)) == baseline
        assert transport._sessions[session.id] is session
    await transport._fire_audio_callbacks(session, b"\x01\x00" * 160)
    await asyncio.gather(*list(neighbor._scheduled_tasks))
    assert neighbor_provider.sent_audio
    await neighbor.close()
    assert not transport._audio_callbacks
    assert not transport._disconnect_callbacks


async def test_disconnect_before_accept_cancels_connection_callback(transport, handler):
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def connect(webrtc_id):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    transport.on_client_connected(connect)
    transport._register_handler("rtc", handler)
    await entered.wait()
    transport._unregister_handler("rtc")
    await asyncio.wait_for(cancelled.wait(), 1)
    assert not transport._connection_tasks


class _Peer:
    def __init__(self, calls: list[str], *, fails: bool = False) -> None:
        self._calls = calls
        self._fails = fails
        # What closing the peer cancels: FastRTC's callback for it.
        self.cancels: asyncio.Task[None] | None = None

    async def close(self) -> None:
        if self.cancels is not None:
            self.cancels.cancel()
            await asyncio.sleep(0)  # a close completes past a yield, or is cut short
        self._calls.append("peer closed")
        if self._fails:
            raise RuntimeError("peer close failed")


class _Stream:
    def __init__(self, calls: list[str], peers: dict[str, _Peer]) -> None:
        self._calls = calls
        self.pcs = peers
        self.connections: dict[str, list[object]] = {}

    def clean_up(self, webrtc_id: str) -> None:
        self._calls.append(f"cleaned {webrtc_id}")


class TestRejectConnection:
    """``reject_connection``: a peer the host will not serve is told why,
    closed and forgotten, each step even when an earlier one fails."""

    async def test_the_peer_is_told_closed_cleaned_and_unregistered(
        self, transport, handler
    ) -> None:
        calls: list[str] = []
        transport._stream = _Stream(calls, {"rtc-1": _Peer(calls)})
        transport._register_handler("rtc-1", handler)
        session = _make_session()
        await transport.accept(session, "rtc-1")
        disconnected: list[str] = []
        transport.on_client_disconnected(lambda s: disconnected.append(s.id))
        with patch.object(handler, "send_message", side_effect=calls.append):
            await transport.reject_connection("rtc-1", message='{"type": "error"}')
        await asyncio.sleep(0)

        assert calls == ['{"type": "error"}', "peer closed", "cleaned rtc-1"]
        assert "rtc-1" not in transport._handlers
        assert disconnected == [session.id]

    async def test_a_failed_send_and_a_failed_close_still_forget_the_peer(
        self, transport, handler
    ) -> None:
        calls: list[str] = []
        transport._stream = _Stream(calls, {"rtc-1": _Peer(calls, fails=True)})
        transport._register_handler("rtc-1", handler)

        with (
            patch.object(handler, "send_message", side_effect=RuntimeError("closed channel")),
            pytest.raises(RuntimeError, match="peer close failed"),
        ):
            await transport.reject_connection("rtc-1", message="bye")

        assert calls == ["peer closed", "cleaned rtc-1"]
        assert "rtc-1" not in transport._handlers

    async def test_an_unknown_peer_is_nothing_to_reject(self, transport) -> None:
        calls: list[str] = []
        transport._stream = _Stream(calls, {})

        await transport.reject_connection("nobody", message="bye")

        assert calls == ["cleaned nobody"]


class TestAuthRefusal:
    """A peer ``auth`` refuses is closed, not left connected with its audio
    ignored (RMK-408)."""

    async def _start(self, transport, auth) -> list[str]:
        from roomkit.voice.realtime.fastrtc_transport import _PassthroughHandler
        from roomkit.webrtc.utils import Context, current_context

        calls: list[str] = []
        peer = _Peer(calls)
        transport._stream = _Stream(calls, {"rtc-1": peer})
        handler = _PassthroughHandler(
            transport, input_sample_rate=16000, output_sample_rate=24000, auth=auth
        )
        token = current_context.set(Context(webrtc_id="rtc-1"))
        try:
            # start_up runs inside FastRTC's callback for the peer, which
            # closing the peer cancels: the cleanup must survive it.
            callback = asyncio.create_task(handler.start_up())
            peer.cancels = callback
            await asyncio.gather(callback, return_exceptions=True)
        finally:
            current_context.reset(token)
        await asyncio.sleep(0)
        await asyncio.gather(*transport._rejections)
        return calls

    async def test_a_peer_auth_refuses_is_closed(self, transport) -> None:
        async def refuse(ctx):
            return None

        calls = await self._start(transport, refuse)

        assert calls == ["peer closed", "cleaned rtc-1"]
        assert "rtc-1" not in transport._handlers

    async def test_a_peer_whose_auth_fails_is_closed(self, transport) -> None:
        async def broken(ctx):
            raise RuntimeError("auth service down")

        calls = await self._start(transport, broken)

        assert calls == ["peer closed", "cleaned rtc-1"]

    async def test_an_admitted_peer_is_registered_and_kept(self, transport) -> None:
        async def admit(ctx):
            return {"user": "u1"}

        calls = await self._start(transport, admit)

        assert calls == []
        assert "rtc-1" in transport._handlers
