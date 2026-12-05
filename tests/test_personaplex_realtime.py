"""Tests for PersonaPlex Realtime provider."""

from __future__ import annotations

import asyncio
import sys
from dataclasses import dataclass
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from roomkit import VoiceSessionEndedError
from roomkit.voice.base import VoiceSession, VoiceSessionState

# Protocol constants (mirror provider)
_MSG_HANDSHAKE = 0x00
_MSG_AUDIO = 0x01
_MSG_TEXT = 0x02
_MSG_CONTROL = 0x03
_MSG_ERROR = 0x05

_CTRL_START = 0x00
_CTRL_PAUSE = 0x02


# -- Mock WebSocket --


class MockWebSocket:
    """Mock WebSocket that yields predefined binary messages."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.sent: list[bytes] = []
        self.closed = False

    def push(self, msg: bytes) -> None:
        self._queue.put_nowait(msg)

    def push_close(self) -> None:
        self._queue.put_nowait(None)

    async def recv(self) -> bytes:
        msg = await self._queue.get()
        if msg is None:
            raise ConnectionError("closed")
        return msg

    async def send(self, data: bytes | str) -> None:
        if isinstance(data, str):
            data = data.encode()
        self.sent.append(data)

    async def close(self) -> None:
        self.closed = True

    def __aiter__(self) -> MockWebSocket:
        return self

    async def __anext__(self) -> bytes:
        msg = await self._queue.get()
        if msg is None:
            raise StopAsyncIteration
        return msg


# -- Helpers --


def _make_session(session_id: str = "test-sess") -> VoiceSession:
    return VoiceSession(
        id=session_id,
        room_id="test-room",
        participant_id="test-user",
        channel_id="test-channel",
    )


@dataclass
class _MockOpusWriter:
    """Fake Opus encoder — append_pcm returns encoded bytes directly."""

    def append_pcm(self, pcm: Any) -> bytes:
        return pcm.tobytes()

    def read_bytes(self) -> bytes:
        return b""


@dataclass
class _MockOpusReader:
    """Fake Opus decoder — append_bytes returns decoded PCM directly."""

    def append_bytes(self, data: bytes) -> np.ndarray:
        if not data:
            return np.array([], dtype=np.float32)
        # Treat stored bytes as float32
        return np.frombuffer(data, dtype=np.float32).copy()

    def read_pcm(self) -> np.ndarray:
        return np.array([], dtype=np.float32)


async def _until(predicate: Any) -> None:
    async with asyncio.timeout(5):
        while not predicate():
            await asyncio.sleep(0.005)


# -- Fixtures --


@pytest.fixture
def mock_ws() -> MockWebSocket:
    return MockWebSocket()


@pytest.fixture
def mock_sphn() -> MagicMock:
    m = MagicMock()
    m.OpusStreamWriter = lambda *_a, **_kw: _MockOpusWriter()
    m.OpusStreamReader = lambda *_a, **_kw: _MockOpusReader()
    return m


@pytest.fixture
def _patch_deps(mock_ws: MockWebSocket, mock_sphn: MagicMock):
    """Patch websockets and sphn for all PersonaPlex tests."""
    mock_ws_mod = MagicMock()
    mock_ws_mod.connect = AsyncMock(return_value=mock_ws)
    with patch.dict(sys.modules, {"websockets": mock_ws_mod, "sphn": mock_sphn}):
        yield


@pytest.fixture
def provider(_patch_deps: None):
    from roomkit.providers.personaplex.realtime import PersonaPlexRealtimeProvider

    return PersonaPlexRealtimeProvider(
        server_url="wss://test:8998/api/chat",
        response_end_timeout=0.03,
    )


# -- Tests --


async def test_connect_sets_active(provider, mock_ws: MockWebSocket) -> None:
    """connect() waits for handshake and sets session ACTIVE."""
    mock_ws.push(bytes([_MSG_HANDSHAKE]))
    mock_ws.push_close()

    session = _make_session()
    await provider.connect(session, system_prompt="Hello", voice="NATM0.pt")

    assert session.state == VoiceSessionState.ACTIVE
    assert session.provider_session_id == session.id
    # Should have sent start control
    assert bytes([_MSG_CONTROL, _CTRL_START]) in mock_ws.sent
    await provider.disconnect(session)


async def test_connect_bad_handshake(provider, mock_ws: MockWebSocket) -> None:
    """connect() raises on missing handshake."""
    mock_ws.push(bytes([_MSG_TEXT]) + b"wrong")

    session = _make_session()
    with pytest.raises(ConnectionError, match="handshake"):
        await provider.connect(session)


async def test_send_audio_encodes_and_sends(provider, mock_ws: MockWebSocket) -> None:
    """send_audio() encodes PCM to Opus and sends with 0x01 prefix."""
    mock_ws.push(bytes([_MSG_HANDSHAKE]))
    mock_ws.push_close()

    session = _make_session()
    await provider.connect(session)

    pcm = np.zeros(480, dtype=np.int16).tobytes()
    await provider.send_audio(session, pcm)

    # Find audio messages (prefixed with 0x01)
    audio_msgs = [m for m in mock_ws.sent if m and m[0] == _MSG_AUDIO]
    assert len(audio_msgs) == 1
    assert len(audio_msgs[0]) > 1  # prefix + payload
    await provider.disconnect(session)


async def test_receive_audio_fires_callback(provider, mock_ws: MockWebSocket) -> None:
    """Receiving audio (0x01) fires on_audio callback with PCM bytes."""
    mock_ws.push(bytes([_MSG_HANDSHAKE]))

    audio_received: list[bytes] = []
    provider.on_audio(lambda _s, audio: audio_received.append(audio))

    session = _make_session()
    await provider.connect(session)

    # Push audio: prefix + float32 samples
    pcm_float = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    mock_ws.push(bytes([_MSG_AUDIO]) + pcm_float.tobytes())
    mock_ws.push_close()

    await _until(lambda: audio_received)  # the receive loop read it

    assert len(audio_received) == 1
    # Should be int16 PCM bytes
    decoded = np.frombuffer(audio_received[0], dtype=np.int16)
    assert len(decoded) == 3
    await provider.disconnect(session)


async def test_receive_text_fires_transcription(provider, mock_ws: MockWebSocket) -> None:
    """Receiving text tokens (0x02) fires transcription callback."""
    mock_ws.push(bytes([_MSG_HANDSHAKE]))

    transcriptions: list[tuple[str, str, bool]] = []
    provider.on_transcription(
        lambda _s, text, role, final: transcriptions.append((text, role, final))
    )

    session = _make_session()
    await provider.connect(session)

    mock_ws.push(bytes([_MSG_TEXT]) + b"Hello")
    mock_ws.push(bytes([_MSG_TEXT]) + b" world")
    mock_ws.push_close()

    await _until(lambda: len(transcriptions) >= 2)

    # Should have partial transcriptions
    assert len(transcriptions) >= 2
    # First partial: "Hello"
    assert transcriptions[0] == ("Hello", "assistant", False)
    # Second partial: "Hello world"
    assert transcriptions[1] == ("Hello world", "assistant", False)
    await provider.disconnect(session)


async def test_receive_error_fires_callback(provider, mock_ws: MockWebSocket) -> None:
    """Receiving error (0x05) fires on_error callback; the server's close
    that follows is the end of the connection."""
    mock_ws.push(bytes([_MSG_HANDSHAKE]))

    errors: list[tuple[str, str]] = []
    provider.on_error(lambda _s, code, msg: errors.append((code, msg)))

    session = _make_session()
    await provider.connect(session)

    mock_ws.push(bytes([_MSG_ERROR]) + b"something broke")
    mock_ws.push_close()

    await _until(lambda: len(errors) == 2)

    assert errors == [
        ("server_error", "something broke"),
        ("connection_closed", "WebSocket closed"),
    ]
    assert session.state == VoiceSessionState.ENDED
    await provider.disconnect(session)


class _OneReaderWebSocket(MockWebSocket):
    """A socket that, as websockets does, refuses a second reader while one
    waits; its START control waits for ``starting`` to be set."""

    def __init__(self) -> None:
        super().__init__()
        self.reading = False
        self.starting = asyncio.Event()
        self.starting.set()
        self.sending_start = asyncio.Event()

    async def send(self, data: bytes | str) -> None:
        if data == bytes([_MSG_CONTROL, _CTRL_START]):
            self.sending_start.set()
            await self.starting.wait()
        await super().send(data)

    async def __anext__(self) -> bytes:
        if self.reading:
            raise RuntimeError("cannot call recv while another coroutine is already running")
        self.reading = True
        try:
            return await super().__anext__()
        finally:
            self.reading = False


async def test_a_connect_overtaken_during_its_start_reads_no_newer_socket(provider) -> None:
    """RMK-2510: a disconnect, then a connect of the id, land while a
    connect sends its START control. That connect then starts no reader:
    the id is the newer connection's, whose socket keeps its one reader."""
    first, second = _OneReaderWebSocket(), _OneReaderWebSocket()
    sys.modules["websockets"].connect = AsyncMock(side_effect=[first, second])
    for ws in (first, second):
        ws.push(bytes([_MSG_HANDSHAKE]))
    first.starting.clear()
    errors: list[str] = []
    provider.on_error(lambda s, code, message: errors.append(code))
    old, new = _make_session(), _make_session()
    connecting = asyncio.create_task(provider.connect(old))
    await asyncio.wait_for(first.sending_start.wait(), 1)

    await provider.disconnect(old)
    await provider.connect(new)
    first.starting.set()
    await asyncio.wait_for(connecting, 1)
    second.push(bytes([_MSG_TEXT]) + b"Hi")
    await _until(lambda: second._queue.empty())

    assert errors == [] and new.state == VoiceSessionState.ACTIVE
    assert old.state == VoiceSessionState.ENDED
    readers = [t for t in asyncio.all_tasks() if t.get_name().startswith("personaplex_recv:")]
    assert len(readers) == 1, "the overtaken connect started a reader"
    await provider.disconnect(new)


async def test_a_connect_whose_start_fails_frees_the_session_id(provider) -> None:
    """RMK-2501: a connect that fails after its connection registered frees
    the id, and closes the socket it opened."""
    first, second = MockWebSocket(), MockWebSocket()
    first.send = AsyncMock(side_effect=ConnectionError("reset"))  # type: ignore[method-assign]
    sys.modules["websockets"].connect = AsyncMock(side_effect=[first, second])
    for ws in (first, second):
        ws.push(bytes([_MSG_HANDSHAKE]))
    session = _make_session()

    with pytest.raises(ConnectionError):
        await provider.connect(session)

    assert first.closed and session.state == VoiceSessionState.ENDED
    again = _make_session()
    await provider.connect(again)
    assert again.state == VoiceSessionState.ACTIVE
    await provider.disconnect(again)


@pytest.mark.parametrize("hang_up_on", ["transcription", "response_start", "audio"])
async def test_a_hang_up_from_a_callback_leaves_nothing_told_after_the_end(
    provider, mock_ws: MockWebSocket, hang_up_on: str
) -> None:
    """RMK-2522: the application hangs up from a callback a word or a frame
    fires. The receive loop goes on past that callback: the connection it
    retired opens no response, tells no audio and schedules no response
    end, so nothing more is told of the session once its disconnect ended
    it."""
    mock_ws.push(bytes([_MSG_HANDSHAKE]))
    session = _make_session()
    heard: list[tuple[str, VoiceSessionState]] = []

    async def hear(what: str, s: VoiceSession) -> None:
        heard.append((what, s.state))
        if what == hang_up_on and s.state == VoiceSessionState.ACTIVE:
            await provider.disconnect(s)

    provider.on_transcription(lambda s, *_: hear("transcription", s))
    provider.on_response_start(lambda s: hear("response_start", s))
    provider.on_audio(lambda s, _: hear("audio", s))
    provider.on_response_end(lambda s: hear("response_end", s))
    await provider.connect(session)
    if hang_up_on == "transcription":
        mock_ws.push(bytes([_MSG_TEXT]) + b"Hi")
    else:
        mock_ws.push(bytes([_MSG_AUDIO]) + np.array([0.5], dtype=np.float32).tobytes())
    mock_ws.push_close()
    await _until(lambda: session.state == VoiceSessionState.ENDED)
    tasks = [t for t in asyncio.all_tasks() if t.get_name().startswith("personaplex_")]
    await asyncio.wait_for(asyncio.gather(*tasks), 1)

    assert [what for what, state in heard if state == VoiceSessionState.ENDED] == []


async def test_a_frame_the_old_socket_still_held_reaches_no_session(
    provider, mock_ws: MockWebSocket
) -> None:
    """RMK-2510: the application hangs up from the callback a server error
    fires, and connects the session again under its id. A word the old
    socket received before its close, which its receive loop still reads,
    reaches neither session: the old connection is retired, and the new one
    is not the old loop's."""
    second = MockWebSocket()
    sys.modules["websockets"].connect = AsyncMock(side_effect=[mock_ws, second])
    for ws in (mock_ws, second):
        ws.push(bytes([_MSG_HANDSHAKE]))
    old, new = _make_session(), _make_session()
    words: list[tuple[VoiceSession, str]] = []
    old_loop: list[asyncio.Task[Any] | None] = []

    async def hang_up_and_call_again(s: VoiceSession, code: str, message: str) -> None:
        old_loop.append(asyncio.current_task())
        await provider.disconnect(s)
        await provider.connect(new)

    provider.on_error(hang_up_and_call_again)
    provider.on_transcription(lambda s, text, role, final: words.append((s, text)))
    await provider.connect(old)
    mock_ws.push(bytes([_MSG_ERROR]) + b"overloaded")
    mock_ws.push(bytes([_MSG_TEXT]) + b"late")
    mock_ws.push_close()
    await _until(lambda: bool(old_loop))
    [loop] = old_loop
    assert loop is not None
    await asyncio.wait_for(loop, 1)

    assert words == []
    assert new.state == VoiceSessionState.ACTIVE
    await provider.disconnect(new)


async def test_a_connect_of_an_ended_session_opens_nothing(
    provider, mock_ws: MockWebSocket
) -> None:
    """RMK-2537: an ended session is refused before a socket opens, and its
    id stays free for the session that replaces it."""
    mock_ws.push(bytes([_MSG_HANDSHAKE]))
    ended = _make_session()
    ended.state = VoiceSessionState.ENDED

    with pytest.raises(VoiceSessionEndedError):
        await provider.connect(ended)

    assert sys.modules["websockets"].connect.await_count == 0
    again = _make_session()
    await provider.connect(again)
    assert again.state == VoiceSessionState.ACTIVE
    await provider.disconnect(again)


@pytest.mark.parametrize("cut", ["cancelled", "disconnected"])
async def test_a_connect_cut_during_its_handshake_closes_its_socket(
    provider, mock_ws: MockWebSocket, cut: str
) -> None:
    """RMK-2537: the server serves one session at a time. A connect cancelled
    while it waits for the handshake, or whose session a disconnect ended
    meanwhile, closes the socket it opened and holds no id."""
    session = _make_session()
    connecting = asyncio.create_task(provider.connect(session))
    await _until(lambda: sys.modules["websockets"].connect.await_count == 1)

    if cut == "cancelled":
        connecting.cancel()
    else:
        await provider.disconnect(session)
        mock_ws.push(bytes([_MSG_HANDSHAKE]))
    with pytest.raises((asyncio.CancelledError, VoiceSessionEndedError)):
        await asyncio.wait_for(connecting, 1)

    assert mock_ws.closed
    second = MockWebSocket()
    second.push(bytes([_MSG_HANDSHAKE]))
    sys.modules["websockets"].connect = AsyncMock(return_value=second)
    again = _make_session()
    await provider.connect(again)
    assert again.state == VoiceSessionState.ACTIVE
    await provider.disconnect(again)


async def test_silent_frames_neither_open_nor_prolong_a_response(
    provider, mock_ws: MockWebSocket
) -> None:
    """RMK-2539: the server answers every frame it reads with one, silence
    included. A silent frame reaches on_audio but opens no response, and a
    stream of them lets the response end after its silence."""
    mock_ws.push(bytes([_MSG_HANDSHAKE]))
    events: list[str] = []
    frames: list[bytes] = []
    provider.on_response_start(lambda _s: events.append("start"))
    provider.on_response_end(lambda _s: events.append("end"))
    provider.on_audio(lambda _s, audio: frames.append(audio))
    session = _make_session()
    await provider.connect(session)
    silence = bytes([_MSG_AUDIO]) + np.zeros(480, dtype=np.float32).tobytes()
    speech = bytes([_MSG_AUDIO]) + np.full(480, 0.2, dtype=np.float32).tobytes()

    for _ in range(3):
        mock_ws.push(silence)
    await _until(lambda: len(frames) == 3)
    assert events == []

    mock_ws.push(speech)

    async def stream_silence() -> None:
        while True:
            mock_ws.push(silence)
            await asyncio.sleep(0.005)

    streaming = asyncio.create_task(stream_silence())
    try:
        await _until(lambda: "end" in events)
    finally:
        streaming.cancel()
    assert events == ["start", "end"]
    await provider.disconnect(session)


async def test_response_start_end(provider, mock_ws: MockWebSocket) -> None:
    """response_start fires on first audio, response_end after silence."""
    mock_ws.push(bytes([_MSG_HANDSHAKE]))

    events: list[str] = []
    provider.on_response_start(lambda _s: events.append("start"))
    provider.on_response_end(lambda _s: events.append("end"))

    session = _make_session()
    await provider.connect(session)

    pcm = np.array([0.5], dtype=np.float32)
    mock_ws.push(bytes([_MSG_AUDIO]) + pcm.tobytes())
    mock_ws.push_close()

    await _until(lambda: "start" in events)
    # Then the response_end timeout (0.03 s in the fixture) of silence.
    await _until(lambda: "end" in events)
    assert events == ["start", "end"]
    await provider.disconnect(session)


async def test_interrupt_sends_pause(provider, mock_ws: MockWebSocket) -> None:
    """interrupt() sends control pause (0x03, 0x02)."""
    mock_ws.push(bytes([_MSG_HANDSHAKE]))
    mock_ws.push_close()

    session = _make_session()
    await provider.connect(session)
    await provider.interrupt(session)

    assert bytes([_MSG_CONTROL, _CTRL_PAUSE]) in mock_ws.sent
    await provider.disconnect(session)


async def test_disconnect_cleanup(provider, mock_ws: MockWebSocket) -> None:
    """disconnect() cancels tasks, closes WS, sets ENDED."""
    mock_ws.push(bytes([_MSG_HANDSHAKE]))
    mock_ws.push_close()

    session = _make_session()
    await provider.connect(session)
    await provider.disconnect(session)

    assert session.state == VoiceSessionState.ENDED
    assert mock_ws.closed


async def test_disconnect_flushes_transcription(provider, mock_ws: MockWebSocket) -> None:
    """disconnect() fires final transcription if text buffer has content."""
    mock_ws.push(bytes([_MSG_HANDSHAKE]))

    transcriptions: list[tuple[str, bool]] = []
    provider.on_transcription(lambda _s, text, _r, final: transcriptions.append((text, final)))

    session = _make_session()
    await provider.connect(session)

    mock_ws.push(bytes([_MSG_TEXT]) + b"partial")
    await _until(lambda: transcriptions)  # the partial, read
    mock_ws.push_close()
    await asyncio.sleep(0.05)

    await provider.disconnect(session)

    # Should have partial + final
    finals = [(t, f) for t, f in transcriptions if f]
    assert len(finals) >= 1
    assert finals[-1][0] == "partial"


async def test_tools_and_temp_warn(provider, mock_ws: MockWebSocket) -> None:
    """Passing tools or temperature logs warnings but doesn't fail."""
    mock_ws.push(bytes([_MSG_HANDSHAKE]))
    mock_ws.push_close()

    session = _make_session()
    # Should not raise
    await provider.connect(
        session,
        tools=[{"type": "function", "name": "test"}],
        temperature=0.5,
    )
    await provider.disconnect(session)


async def test_send_event_control(provider, mock_ws: MockWebSocket) -> None:
    """send_event() can send raw control messages."""
    mock_ws.push(bytes([_MSG_HANDSHAKE]))
    mock_ws.push_close()

    session = _make_session()
    await provider.connect(session)

    await provider.send_event(session, {"type": "control", "action": 1})
    assert bytes([_MSG_CONTROL, 1]) in mock_ws.sent

    await provider.send_event(session, {"type": "ping"})
    assert bytes([0x06]) in mock_ws.sent
    await provider.disconnect(session)


async def test_close_disconnects_all(provider, mock_ws: MockWebSocket) -> None:
    """close() disconnects all active sessions."""
    mock_ws.push(bytes([_MSG_HANDSHAKE]))
    mock_ws.push_close()

    session = _make_session()
    await provider.connect(session)
    await provider.close()

    assert session.state == VoiceSessionState.ENDED
