"""Drive Qwen Live's documented wire through the provider, without a service."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import runpy
import signal
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from roomkit import RoomKit
from roomkit.channels.realtime_voice import RealtimeVoiceChannel
from roomkit.providers.ai import ProviderError
from roomkit.voice import VoiceSession, VoiceSessionState
from roomkit.voice.realtime import QwenLiveConfig, QwenLiveProvider
from roomkit.voice.realtime.mock import MockRealtimeTransport
from roomkit.voice.realtime.reasoning import ReasoningBackend


class Socket:
    def __init__(self) -> None:
        self.incoming: asyncio.Queue[Any] = asyncio.Queue()
        self.sent: list[dict[str, Any]] = []
        self.closed = False
        self.rejection: dict[str, Any] | None = None

    def push(self, kind: str, **fields: Any) -> None:
        self.incoming.put_nowait(json.dumps({"type": kind, **fields}))

    async def recv(self) -> str:
        return await self.incoming.get()

    def __aiter__(self) -> Socket:
        return self

    async def __anext__(self) -> str:
        data = await self.recv()
        if data is None:
            raise StopAsyncIteration
        return data

    async def send(self, data: str) -> None:
        event = json.loads(data)
        self.sent.append(event)
        if event["type"] == "session.update":
            self.push("session.created", session={"id": "socket"})
            if self.rejection is not None:
                self.incoming.put_nowait(json.dumps(self.rejection))
            else:
                self.push("session.updated", session=event["session"])
        if event["type"] == "session.close":
            self.push("session.closed", usage={"seconds": 7})

    async def close(self) -> None:
        self.closed = True
        self.incoming.put_nowait(None)


@pytest.fixture
def socket(monkeypatch: pytest.MonkeyPatch) -> Socket:
    ws = Socket()
    monkeypatch.setattr("websockets.asyncio.client.connect", AsyncMock(return_value=ws))
    return ws


@pytest.fixture
def session() -> VoiceSession:
    return VoiceSession(id="voice", room_id="room", channel_id="qwen", participant_id="user")


async def test_duplex_audio_and_transcripts_reach_the_channel_contract(
    socket: Socket, session: VoiceSession
) -> None:
    provider = QwenLiveProvider(QwenLiveConfig("test"))
    signals = []
    received = []
    transcript = []
    provider.on_response_start(lambda s: signals.append("start"))
    provider.on_response_end(lambda s: signals.append("end"))
    provider.on_transcription(lambda s, text, role, final: transcript.append((role, text, final)))
    provider.on_audio(lambda s, data: received.append(data))
    await provider.connect(session, system_prompt="Speak English")
    await provider.send_audio(session, b"\x01\x02")
    assert socket.sent[0]["session"]["model"] == "qwen-audio-4.0-realtime-preview"
    assert socket.sent[0]["session"]["turn_detection"] == {"type": "duplex"}
    assert base64.b64decode(socket.sent[1]["audio"]) == b"\x01\x02"
    for role, line in (("input", "Hello"), ("output", "Hi")):
        socket.push(f"session.{role}_transcript.delta", delta=line)
    socket.push("session.output_audio.delta", delta="AQI=")
    await provider.disconnect(session)
    assert signals == ["start", "end"]
    assert received == [b"\x01\x02"]
    assert ("user", "Hello", True) in transcript and ("assistant", "Hi", True) in transcript
    assert socket.closed and session._last_usage["live_seconds"] == 7


async def test_frontend_replays_one_completed_call_once(
    socket: Socket, session: VoiceSession
) -> None:
    provider = QwenLiveProvider(QwenLiveConfig("test", frontend_tools=True))
    calls = []

    async def answer(s: VoiceSession, call_id: str, name: str, arguments: Any) -> None:
        calls.append((name, arguments))
        await provider.submit_tool_result(s, call_id, "37")

    provider.on_tool_call(answer)
    await provider.connect(session, tools=[{"name": "stock", "parameters": {"type": "object"}}])
    assert socket.sent[0]["session"]["tools"][0]["name"] == "stock"
    item = {
        "type": "function_call",
        "status": "completed",
        "call_id": "f0:call_1",
        "name": "stock",
        "arguments": "{}",
    }
    received = asyncio.Event()
    provider.on_transcription(lambda *args: received.set())
    for item_id in ("first", "second"):
        for kind in ("added", "done"):
            socket.push(
                "session.event",
                event={"type": f"response.output_item.{kind}", "item": {**item, "id": item_id}},
            )
    for _ in range(2):
        socket.push(
            "session.event",
            event_id="replayed",
            event={"type": "response.output_item.done", "item": item},
        )
    socket.push("session.input_transcript.delta", delta="Next")
    await asyncio.wait_for(received.wait(), 1)
    await provider.disconnect(session)
    assert calls == [("stock", {})] * 3
    assert [e["item"] for e in socket.sent if e["type"] == "session.item.create"] == [
        {"type": "function_call_output", "call_id": "f0:call_1", "output": "37"},
    ] * 3
    assert all(e["type"] != "response.create" for e in socket.sent)


@pytest.mark.parametrize("frontend_tools", [False, True])
async def test_hosted_reasoning_warns_and_keeps_no_integrator_transcript(
    socket: Socket, caplog: pytest.LogCaptureFixture, frontend_tools: bool
) -> None:
    provider = QwenLiveProvider(QwenLiveConfig("test", frontend_tools=frontend_tools))
    backend = AsyncMock(spec=ReasoningBackend)
    async with RoomKit() as kit:
        channel = RealtimeVoiceChannel(
            "qwen",
            provider=provider,
            transport=MockRealtimeTransport(),
            reasoning_backend=backend,
        )
        kit.register_channel(channel)
        await kit.create_room(room_id="room")
        await kit.attach_channel("room", "qwen")
        await channel.start_session("room", "caller", object())
        transcript = []
        provider.on_transcription(lambda _s, text, role, _final: transcript.append((role, text)))
        delegated = asyncio.Event()
        provider.on_delegation(lambda *_: delegated.set())
        socket.push("session.input_transcript.delta", delta="When is my flight?")
        socket.push("session.delegation.created", delegation_id="flight")
        await asyncio.wait_for(delegated.wait(), 2)
        assert ("user", "When is my flight?") in transcript
        assert not channel._transcript_ledger
        warnings = [r for r in caplog.records if "reasoning_backend" in r.getMessage()]
        assert len(warnings) == 1
        assert warnings[0].levelno == logging.WARNING and "QwenLive" in warnings[0].getMessage()
    backend.run.assert_not_called()
    backend.session_ended.assert_not_awaited()
    backend.close.assert_awaited_once_with()


async def test_hosted_delegation_is_announced_once(socket: Socket, session: VoiceSession) -> None:
    provider = QwenLiveProvider(QwenLiveConfig("test"))
    targets = []
    provider.on_delegation(lambda s, task, target: targets.append((task, target)))
    await provider.connect(session)
    for summary in ("Check inventory", "Black umbrellas"):
        socket.push("session.delegation.created", delegation_id="task", summary=summary)
    socket.push("response.event", delegation_id="task", event={"type": "delegation.completed"})
    await provider.disconnect(session)
    assert targets == [("task", "hosted")]


async def test_hosted_results_report_backend_usage_without_running_its_tools(
    socket: Socket,
    session: VoiceSession,
) -> None:
    provider = QwenLiveProvider(QwenLiveConfig("test", backend_model="qwen4-max"))
    reports = []
    provider.on_usage(lambda s, usage: reports.append(usage))
    calls = []
    provider.on_tool_call(lambda *call: calls.append(call))
    await provider.connect(session)
    assert socket.sent[0]["session"]["delegation"]["responses"] == {"model": "qwen4-max"}
    socket.push(
        "response.event",
        event={
            "type": "response.output_item.done",
            "item": {
                "type": "function_call",
                "status": "completed",
                "call_id": "host-call",
                "name": "stock",
                "arguments": "{}",
            },
        },
    )
    socket.push(
        "response.event",
        event={
            "type": "response.completed",
            "response": {"model": "qwen4-max", "usage": {"total_tokens": 12}},
        },
    )
    await provider.disconnect(session)
    assert reports == [
        {"backend": {"model": "qwen4-max", "total_tokens": 12}},
        {"live_seconds": 7},
    ]
    assert not calls


_TTS_REFUSAL = {
    "type": "error",
    "error": {
        "type": "server_error",
        "code": "PROTOCOL_ERROR",
        "message": "TTS session.config failed: {'error': {'message': 'CUDA out of memory. "
        "Tried to allocate 48.00 MiB. GPU 0 has a total capacity of 71.12 GiB'}}",
        "details": {"upstream_code": "409", "request_id": "sess_example", "retryable": False},
    },
}


@pytest.mark.parametrize(
    ("event", "expected", "retryable"),
    [
        (
            _TTS_REFUSAL,
            ("QwenCloud", "GPU memory", "speech synthesis", "PROTOCOL_ERROR", "sess_example"),
            False,
        ),
        (
            {"type": "error", "error": {"code": "invalid_session_configuration"}},
            ("invalid_session_configuration",),
            False,
        ),
        (
            {
                "type": "error",
                "error": {
                    "message": "Endpoint busy.\nPlease wait.\x07" + "test " * 200,
                    "details": {"retryable": True},
                },
            },
            ("Endpoint busy.",),
            True,
        ),
        ({"type": "session.closed", "reason": "Maintenance"}, ("Maintenance",), False),
    ],
)
async def test_refused_setup_releases_the_socket(
    socket: Socket,
    session: VoiceSession,
    event: dict[str, Any],
    expected: tuple[str, ...],
    retryable: bool,
) -> None:
    socket.rejection = event
    provider = QwenLiveProvider(QwenLiveConfig("test"))
    with pytest.raises(ProviderError) as caught:
        await provider.connect(session)
    # Worker processes may reconstruct the exception from its message and state.
    error = deepcopy(caught.value)
    assert str(error) == str(caught.value)
    assert error.provider == "QwenCloud"
    assert isinstance(error, RuntimeError)  # Existing callers can still handle it.
    assert error.retryable is retryable
    assert getattr(error, "event", None) == event
    message = str(error)
    assert all(word in message for word in expected)
    assert len(message) < 350 and len(message.splitlines()) == 1
    assert message.isprintable()
    assert "Tried to allocate" not in message
    assert socket.closed
    assert session.state != VoiceSessionState.ACTIVE


def test_microphone_cli_reports_cloud_refusal_once(
    socket: Socket, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from roomkit.voice import backends
    from roomkit.voice.realtime import MockRealtimeTransport

    examples = Path(__file__).resolve().parents[3] / "examples"
    monkeypatch.syspath_prepend(str(examples))
    transport = MockRealtimeTransport()
    monkeypatch.setitem(vars(backends), "LocalAudioBackend", lambda **kw: transport)
    monkeypatch.setattr(
        "shared.run_until_stopped",
        AsyncMock(side_effect=AssertionError("Refused session started")),
    )
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test")
    monkeypatch.setenv("AEC", "0")
    socket.rejection = _TTS_REFUSAL
    caplog.set_level(logging.INFO)
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(examples / "realtime_voice_local_qwen.py"), run_name="__main__")
    # A SystemExit message is printed once on stderr and exits with status 1.
    assert str(stopped.value.code).count("sess_example") == 1
    assert "sess_example" not in caplog.text
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR or r.exc_info]
    assert [c.method for c in transport.calls].count("disconnect") == 1
    assert [p["type"] for p in socket.sent] == ["session.update"]


@pytest.mark.parametrize(
    ("role", "silent"), [("system", False), ("assistant", False), ("user", True)]
)
async def test_unscoped_injection_is_not_sent_as_user_speech(
    socket: Socket, session: VoiceSession, role: str, silent: bool
) -> None:
    provider = QwenLiveProvider(QwenLiveConfig("test"))
    await provider.connect(session)
    result = await provider.inject_text(session, "A private instruction", role=role, silent=silent)
    assert result.status == "not_sent"
    assert [e["type"] for e in socket.sent] == ["session.update"]
    await provider.close()


async def test_disabled_frontend_never_runs_a_tool(socket: Socket, session: VoiceSession) -> None:
    provider = QwenLiveProvider(QwenLiveConfig("test"))
    calls = []
    provider.on_tool_call(lambda *args: calls.append(args))
    await provider.connect(session)
    socket.push(
        "session.event",
        event={
            "type": "response.output_item.done",
            "item": {"type": "function_call", "call_id": "1", "name": "lookup", "arguments": "{}"},
        },
    )
    await provider.disconnect(session)
    assert not calls


async def test_a_remote_close_can_close_the_provider_and_reconnect(
    socket: Socket, session: VoiceSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = QwenLiveProvider(QwenLiveConfig("test"))
    closed = asyncio.Event()

    async def on_error(*args: Any) -> None:
        await provider.close()
        closed.set()

    provider.on_error(on_error)
    await provider.connect(session)
    socket.push("session.closed", reason="session limit")
    await asyncio.wait_for(closed.wait(), 0.5)
    session.renegotiate()
    monkeypatch.setattr("websockets.asyncio.client.connect", AsyncMock(return_value=Socket()))
    await provider.connect(session)
    await provider.disconnect(session)


@pytest.mark.parametrize("held", ["connected", "connecting"])
async def test_a_connect_of_a_session_id_in_use_is_refused(
    socket: Socket, session: VoiceSession, monkeypatch: pytest.MonkeyPatch, held: str
) -> None:
    """RMK-2501: refused with every realtime provider's words and error, a
    RuntimeError that is the ValueError Qwen raised before."""
    provider = QwenLiveProvider(QwenLiveConfig("test"))
    connecting = None
    if held == "connected":
        await provider.connect(session)
    else:
        started = asyncio.Event()

        async def handshake(*args: Any, **kwargs: Any) -> None:
            started.set()
            await asyncio.Future()

        monkeypatch.setattr("websockets.asyncio.client.connect", handshake)
        connecting = asyncio.create_task(provider.connect(session))
        await started.wait()

    again = VoiceSession(id="voice", room_id="room", channel_id="qwen", participant_id="user")
    with pytest.raises(RuntimeError, match="QwenLive: session id 'voice' is in use by a ") as e:
        await provider.connect(again)
    assert isinstance(e.value, ValueError)
    assert str(e.value).endswith("connection connected or connecting; refused, not reconciled")
    if connecting is not None:
        connecting.cancel()
        await asyncio.wait([connecting])
    else:
        await provider.disconnect(session)


@pytest.mark.parametrize("same_session", [False, True], ids=["new-session", "same-session"])
async def test_a_connect_from_the_error_callback_of_a_lost_connection_is_accepted(
    monkeypatch: pytest.MonkeyPatch, same_session: bool
) -> None:
    """RMK-2520: a lost connection is reported once its session is ended and
    its id free: the error callback connects the session again."""
    sockets = [Socket(), Socket()]
    opened: list[Socket] = []

    async def handshake(*args: Any, **kwargs: Any) -> Socket:
        opened.append(sockets[len(opened)])
        return opened[-1]

    monkeypatch.setattr("websockets.asyncio.client.connect", handshake)
    provider = QwenLiveProvider(QwenLiveConfig("test"))
    lost = VoiceSession(id="voice", room_id="room", channel_id="qwen", participant_id="user")
    again = (
        lost
        if same_session
        else VoiceSession(id="voice", room_id="room", channel_id="qwen", participant_id="user")
    )
    heard: list[tuple[VoiceSession, VoiceSessionState]] = []
    connected: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    async def connect_again(s: VoiceSession, code: str, message: str) -> None:
        heard.append((s, s.state))
        if same_session:
            s.renegotiate()
        try:
            await provider.connect(again)
        except Exception as exc:
            connected.set_exception(exc)
        else:
            connected.set_result(None)

    provider.on_error(connect_again)
    await provider.connect(lost)
    sockets[0].incoming.put_nowait(None)
    await asyncio.wait_for(connected, 1)

    assert heard == [(lost, VoiceSessionState.ENDED)]
    assert again.state == VoiceSessionState.ACTIVE and not sockets[1].closed
    await provider.disconnect(again)
    assert sockets[1].closed


async def test_a_call_queued_behind_a_hang_up_from_its_callback_reaches_no_session(
    socket: Socket, session: VoiceSession
) -> None:
    """RMK-2541: the application hangs up from a call's callback, which runs
    in the reader. A call the socket still holds behind it is told to no
    session."""
    provider = QwenLiveProvider(QwenLiveConfig("test", frontend_tools=True))
    told: list[str] = []

    def call(call_id: str) -> None:
        item = {
            "type": "function_call",
            "status": "completed",
            "call_id": call_id,
            "name": "stock",
        }
        socket.push(
            "session.event",
            event={"type": "response.output_item.done", "item": {**item, "id": call_id}},
        )

    async def hang_up(s: VoiceSession, call_id: str, name: str, arguments: Any) -> None:
        told.append(call_id)
        if call_id == "c1":
            call("c2")
            await provider.disconnect(s)

    provider.on_tool_call(hang_up)
    await provider.connect(session, tools=[{"name": "stock", "parameters": {"type": "object"}}])
    reader = provider._sessions[session.id].reader
    call("c1")
    assert reader is not None
    await asyncio.wait_for(reader, 1)

    assert told == ["c1"]


@pytest.mark.parametrize("new_connection", ["connected", "connecting"])
async def test_a_stale_disconnect_spares_the_newer_connection(
    monkeypatch: pytest.MonkeyPatch, new_connection: str
) -> None:
    """RMK-2510: once a new session object holds the id, the old one's
    disconnect cancels no connect and closes no connection but its own."""
    sockets = [Socket(), Socket()]
    opened: list[Socket] = []
    gate, second = asyncio.Event(), asyncio.Event()
    gate.set()

    async def handshake(*args: Any, **kwargs: Any) -> Socket:
        opened.append(sockets[len(opened)])
        if len(opened) == 2:
            second.set()
        await gate.wait()
        return opened[-1]

    monkeypatch.setattr("websockets.asyncio.client.connect", handshake)
    provider = QwenLiveProvider(QwenLiveConfig("test"))
    old, new, third = (
        VoiceSession(id="voice", room_id="room", channel_id="qwen", participant_id="user")
        for _ in range(3)
    )
    await provider.connect(old)
    await provider.disconnect(old)
    if new_connection == "connecting":
        gate.clear()
    connecting = asyncio.create_task(provider.connect(new))
    await asyncio.wait_for(second.wait(), 1)
    if new_connection == "connected":
        await connecting

    await provider.disconnect(old)

    gate.set()
    await asyncio.wait_for(connecting, 1)
    assert new.state == VoiceSessionState.ACTIVE and not sockets[1].closed
    with pytest.raises(RuntimeError, match="session id 'voice' is in use"):
        await provider.connect(third)
    await provider.disconnect(new)
    assert sockets[1].closed


async def test_a_stale_session_s_calls_reach_not_the_newer_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RMK-2521: once a new session object holds the id, the old one's calls
    go out on no connection, as on a session not connected, and a result it
    submits leaves the new connection's call owed."""
    sockets = [Socket(), Socket()]
    opened: list[Socket] = []

    async def handshake(*args: Any, **kwargs: Any) -> Socket:
        opened.append(sockets[len(opened)])
        return opened[-1]

    monkeypatch.setattr("websockets.asyncio.client.connect", handshake)
    provider = QwenLiveProvider(QwenLiveConfig("test", frontend_tools=True))
    issued = asyncio.Event()
    provider.on_tool_call(lambda *args: issued.set())
    old, new = (
        VoiceSession(id="voice", room_id="room", channel_id="qwen", participant_id="user")
        for _ in range(2)
    )
    tools = [{"name": "stock", "parameters": {"type": "object"}}]
    await provider.connect(old, tools=tools)
    await provider.disconnect(old)
    await provider.connect(new, tools=tools)
    item = {"type": "function_call", "status": "completed", "call_id": "c1", "name": "stock"}
    sockets[1].push("session.event", event={"type": "response.output_item.done", "item": item})
    await asyncio.wait_for(issued.wait(), 1)
    before = len(sockets[1].sent)

    await provider.send_audio(old, b"\x01\x02")
    injected = await provider.inject_text(old, "Hello")
    await provider.submit_tool_result(old, "c1", "37")
    with pytest.raises(RuntimeError, match="not connected"):
        await provider.send_event(old, {"type": "session.item.create"})

    assert injected.status == "not_sent"
    assert len(sockets[1].sent) == before
    assert provider._holds_tool_call(new, "c1")
    await provider.disconnect(new)


async def test_shutdown_waits_only_for_the_handshake(
    socket: Socket, session: VoiceSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = QwenLiveProvider(QwenLiveConfig("test"))
    started = asyncio.Event()
    release = asyncio.Event()

    async def handshake(*args: Any, **kwargs: Any) -> None:
        started.set()
        await asyncio.Future()

    async def application() -> None:
        try:
            await provider.connect(session)
        except asyncio.CancelledError:
            await release.wait()

    monkeypatch.setattr("websockets.asyncio.client.connect", handshake)
    app = asyncio.create_task(application())
    await started.wait()
    try:
        await asyncio.wait_for(provider.disconnect(session), 0.5)
        assert not app.done()
    finally:
        release.set()
        await asyncio.gather(app, return_exceptions=True)


@pytest.mark.parametrize("gap", [float("nan"), float("inf")])
def test_turn_gap_must_be_finite(gap: float) -> None:
    with pytest.raises(ValueError):
        QwenLiveConfig("test", turn_gap_s=gap)


async def test_user_text_opens_a_native_turn(socket: Socket, session: VoiceSession) -> None:
    provider = QwenLiveProvider(QwenLiveConfig("test"))
    await provider.connect(session)
    result = await provider.inject_text(session, "What color is a banana?")
    assert result.status == "sent"
    assert [event["type"] for event in socket.sent] == ["session.update", "session.item.create"]
    assert socket.sent[-1]["item"] == {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "What color is a banana?"}],
    }
    await provider.disconnect(session)
    assert (await provider.inject_text(session, "Another question")).status == "not_sent"


async def test_cancellation_at_session_updated_releases_the_socket(
    socket: Socket, session: VoiceSession
) -> None:
    provider = QwenLiveProvider(QwenLiveConfig("test"))
    recv = socket.recv

    async def cancel_after_ack() -> str:
        data = await recv()
        if json.loads(data)["type"] == "session.updated":
            asyncio.get_running_loop().call_soon(application.cancel)
        return data

    socket.recv = cancel_after_ack
    application = asyncio.create_task(provider.connect(session))
    with pytest.raises(asyncio.CancelledError):
        await application
    await provider.send_audio(session, bytes(2))
    assert socket.closed and session.state != VoiceSessionState.ACTIVE
    assert not any(event["type"] == "session.input_audio.append" for event in socket.sent)


async def test_close_starts_both_sockets_before_waiting_for_the_first(
    socket: Socket, session: VoiceSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = QwenLiveProvider(QwenLiveConfig("test"))
    await provider.connect(session)
    other = Socket()
    monkeypatch.setattr("websockets.asyncio.client.connect", AsyncMock(return_value=other))
    await provider.connect(
        VoiceSession(id="other", room_id="room", channel_id="qwen", participant_id="other")
    )
    release = asyncio.Event()
    original_send = socket.send

    async def wait_to_send(data: str) -> None:
        if json.loads(data)["type"] == "session.close":
            await release.wait()
        await original_send(data)

    socket.send = wait_to_send
    shutdown = asyncio.create_task(provider.close())
    try:
        async with asyncio.timeout(0.5):
            while not other.closed:
                await asyncio.sleep(0.005)
    finally:
        release.set()
        await shutdown


async def test_replaced_reader_leaves_new_connection_calls_answerable(
    socket: Socket, session: VoiceSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = QwenLiveProvider(QwenLiveConfig("test", frontend_tools=True))
    tool = {"name": "lookup", "parameters": {"type": "object"}}
    booked = asyncio.Event()
    replacement = Socket()
    provider.on_tool_call(lambda *args: booked.set())

    async def reconnect(*args: Any) -> None:
        await provider.disconnect(session)
        session.renegotiate()
        await provider.connect(session, tools=[tool])
        replacement.push(
            "session.event",
            event={
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "id": "item2",
                    "call_id": "call2",
                    "name": "lookup",
                    "arguments": "{}",
                },
            },
        )
        await booked.wait()

    provider.on_error(reconnect)
    await provider.connect(session, tools=[tool])
    monkeypatch.setattr("websockets.asyncio.client.connect", AsyncMock(return_value=replacement))
    reader = provider._sessions[session.id].reader
    assert reader is not None
    socket.push("error", error={"code": "connection_issue", "message": "restart"})
    await asyncio.wait_for(reader, 1)
    await provider.submit_tool_result(session, "call2", "37")
    assert replacement.sent[-1]["item"]["output"] == "37"
    await provider.disconnect(session)


async def test_microphone_example_stores_the_final_transcript_on_stop(
    socket: Socket, monkeypatch: pytest.MonkeyPatch
) -> None:
    from roomkit import RoomKit, TextContent
    from roomkit.store import InMemoryStore
    from roomkit.voice.realtime import MockRealtimeTransport

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "examples"))
    from examples import realtime_voice_local_qwen as demo

    store = InMemoryStore()
    kit = RoomKit(store=store)
    monkeypatch.setattr(demo, "RoomKit", lambda: kit)
    monkeypatch.setattr(demo, "LocalAudioBackend", lambda **kwargs: MockRealtimeTransport())
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test")
    monkeypatch.setenv("AEC", "0")
    # Stop through the demo's normal signal handler without sending SIGINT to pytest.
    monkeypatch.setattr(
        asyncio.get_running_loop(),
        "add_signal_handler",
        lambda sig, cb: cb() if sig == signal.SIGINT else None,
    )
    send = socket.send

    async def send_with_final_words(data: str) -> None:
        if json.loads(data)["type"] == "session.close":
            socket.push("session.input_transcript.delta", delta="Goodbye.")
        await send(data)

    monkeypatch.setattr(socket, "send", send_with_final_words)
    await demo.main()
    events = await store.list_events("qwen-demo")
    assert [e.content.body for e in events if isinstance(e.content, TextContent)] == ["Goodbye."]


@pytest.mark.parametrize("with_aec", [True, False])
async def test_microphone_example_plays_across_a_late_qwen_packet(
    monkeypatch: pytest.MonkeyPatch,
    with_aec: bool,
) -> None:
    from roomkit.voice.pipeline.aec.mock import MockAECProvider
    from tests.test_voice_local import _drain_block, _mock_sounddevice

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "examples"))
    from examples import realtime_voice_local_qwen as demo

    aec = MockAECProvider()
    if with_aec:
        monkeypatch.delenv("AEC", raising=False)
        monkeypatch.setattr(demo, "build_aec", lambda *args: aec)
    else:
        monkeypatch.setenv("AEC", "0")
    monkeypatch.setitem(sys.modules, "sounddevice", _mock_sounddevice())
    transport = demo.build_transport()
    session = await transport.connect("room", "user", "qwen")
    try:
        await transport.accept(session, None)
        # 160 ms of PCM per packet. The second packet is 60 ms late.
        packet = b"\x01\x01" * 3840
        rendered = []
        for tick in range(28):
            if tick in (0, 11):
                await transport.send_audio(session, packet)
            if tick == 11:
                transport.end_of_response(session)
            rendered.append(_drain_block(transport))
        played = b"".join(rendered).strip(b"\x00")
        assert played == packet * 2
        assert transport.rt_underruns == 0
        if with_aec:
            assert {f.sample_rate for f in aec.reference_frames} == {16000}
            assert any(any(f.data) for f in aec.reference_frames)
    finally:
        await transport.close()


def test_microphone_example_requires_headphones_when_aec_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "examples"))
    from examples import realtime_voice_local_qwen as demo

    monkeypatch.delenv("AEC", raising=False)
    monkeypatch.setattr(demo, "build_aec", lambda *args: None)
    with pytest.raises(SystemExit, match="headphones with AEC=0"):
        demo.build_transport()
