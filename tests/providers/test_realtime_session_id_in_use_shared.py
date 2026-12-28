"""A connect of a session id in use is refused, on every realtime provider
(RMK-2501).

A provider keys a session by its id. A second connect of an id whose
connection is connected, or still connecting, took that connection's place,
which nothing then closed. It is refused now, not reconciled, as
``RealtimeAVBridge`` refuses a call's (RMK-2479): it opens nothing and leaves
that connection as it is. A connection's teardown frees the id, and so does a
connect that fails or is cancelled. Qwen's and Rime's providers, which
refused already, are pinned in their own files.

A connection lost frees its id before the application hears of the loss: the
error callback can connect the session again.

A disconnect acts on the connection of the session object it is handed
(RMK-2510): once another session object holds the id, an old one's
disconnect leaves that connection as it is, and a session connected again
while its disconnect closed the old connection stays connected.
"""

from __future__ import annotations

import asyncio
import json
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from pydantic import SecretStr
from roomkit_providers.anam import realtime as anam_realtime

from roomkit.core.exceptions import RoomKitError
from roomkit.providers.anam.config import AnamConfig
from roomkit.providers.deepgram.config import DeepgramAgentConfig
from roomkit.providers.deepgram.realtime import DeepgramAgentProvider
from roomkit.providers.elevenlabs.config import ElevenLabsRealtimeConfig
from roomkit.providers.elevenlabs.realtime import ElevenLabsRealtimeProvider
from roomkit.providers.gemini.realtime import GeminiLiveProvider
from roomkit.providers.openai.realtime import OpenAIRealtimeProvider
from roomkit.providers.personaplex.realtime import PersonaPlexRealtimeProvider
from roomkit.providers.xai.realtime import XAIRealtimeProvider
from roomkit.voice.base import VoiceSession, VoiceSessionState
from roomkit.voice.realtime import VoiceInjectionResult
from roomkit.voice.realtime.mock import MockRealtimeProvider
from roomkit.voice.realtime.provider import RealtimeVoiceProvider
from tests.conference.test_conference_realtime import until
from tests.test_openai_live import _FakeWS as _OpenAIFakeWS
from tests.test_openai_live import _provider as _openai_live_provider
from tests.test_openai_live import _started
from tests.test_realtime_deepgram import _FakeWS as _DeepgramFakeWS
from tests.test_realtime_elevenlabs import _FakeAsyncConversation, _install_fake_sdk

_REFUSED = "is in use by a connection connected or connecting; refused, not reconciled"
_TOOL = {"name": "lookup", "description": "Look up", "parameters": {"type": "object"}}
_ENDED = object()


def _session() -> VoiceSession:
    return VoiceSession(id="s1", room_id="r1", participant_id="u1", channel_id="rt")


class _Wire:
    """A provider over a fake service. Each connection it opens passes
    ``gate`` first, while the provider's connect() awaits, and is listed in
    ``opened``. Each close of a connection passes ``close_gate``."""

    kwargs: dict[str, Any] = {}

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.monkeypatch = monkeypatch
        self.gate = asyncio.Event()
        self.gate.set()
        self.waiting = 0
        self.opened: list[Any] = []
        self.close_gate = asyncio.Event()
        self.close_gate.set()
        self.closing = 0

    async def _through_gate(self) -> None:
        self.waiting += 1
        await self.gate.wait()

    async def _through_close_gate(self) -> None:
        self.closing += 1
        await self.close_gate.wait()

    def provider(self) -> RealtimeVoiceProvider:
        raise NotImplementedError

    async def connect(self, provider: RealtimeVoiceProvider, session: VoiceSession) -> None:
        """Connect *session* the whole way, answering the service's side."""
        await provider.connect(session, **self.kwargs)

    def closed(self, index: int) -> bool:
        return bool(self.opened[index].closed)

    async def lose(self, index: int) -> None:
        """The service drops connection *index*."""
        raise NotImplementedError

    async def leave_work(self, provider: RealtimeVoiceProvider, index: int) -> None:
        """Have connection *index* hold what its disconnect tells the
        application of: a call it abandons, or a response it ends."""
        raise NotImplementedError

    async def _heard(self, register: Any, push: Any) -> None:
        heard = asyncio.Event()
        register(lambda *args: heard.set())
        push()
        await asyncio.wait_for(heard.wait(), timeout=1.0)

    def received(self, index: int) -> int:
        """How many messages connection *index* carried to the service."""
        return len(self.opened[index].sent)


class _OpenAISocket(_OpenAIFakeWS):
    """A socket whose close, and whose ``session.close`` (OpenAI Live's
    disconnect waits for the answer to it), pass the wire's close gate."""

    def __init__(self, wire: _Wire) -> None:
        super().__init__()
        self.wire = wire

    async def send(self, message: str) -> None:
        await super().send(message)
        if self.sent[-1].get("type") == "session.close":
            await self.wire._through_close_gate()

    async def close(self) -> None:
        await self.wire._through_close_gate()
        await super().close()


def _function_call_done(call_id: str) -> dict[str, Any]:
    item = {"type": "function_call", "call_id": call_id, "name": "lookup", "arguments": "{}"}
    return {"type": "response.output_item.done", "item": item}


class _OpenAIWire(_Wire):
    kwargs = {"input_sample_rate": 24000, "output_sample_rate": 24000}

    def provider(self) -> RealtimeVoiceProvider:
        provider = OpenAIRealtimeProvider(api_key="sk", model="gpt-realtime-2.1")
        provider._import_websockets = lambda: SimpleNamespace(connect=self._open)
        return provider

    async def _open(self, *args: Any, **kwargs: Any) -> _OpenAIFakeWS:
        await self._through_gate()
        self.opened.append(_OpenAISocket(self))
        return self.opened[-1]

    async def lose(self, index: int) -> None:
        self.opened[index].end()

    async def leave_work(self, provider: RealtimeVoiceProvider, index: int) -> None:
        await self._heard(provider.on_tool_call, lambda: self.call(index, "c1"))

    def call(self, index: int, call_id: str) -> None:
        """The service issues a tool call on connection *index*."""
        self.opened[index].push(_function_call_done(call_id))


class _XAIWire(_OpenAIWire):
    def provider(self) -> RealtimeVoiceProvider:
        provider = XAIRealtimeProvider(api_key="xai")
        provider._import_websockets = lambda: SimpleNamespace(connect=self._open)
        return provider


class _OpenAILiveWire(_Wire):
    def provider(self) -> RealtimeVoiceProvider:
        provider = _openai_live_provider()
        provider._import_websockets = lambda: SimpleNamespace(connect=self._open)
        return provider

    async def _open(self, *args: Any, **kwargs: Any) -> _OpenAIFakeWS:
        await self._through_gate()
        self.opened.append(_OpenAISocket(self))
        self.opened[-1].push(_started())
        return self.opened[-1]

    async def lose(self, index: int) -> None:
        self.opened[index].end()

    async def leave_work(self, provider: RealtimeVoiceProvider, index: int) -> None:
        """The model starts to say a turn, whose final its disconnect tells."""
        delta = {"type": "session.output_transcript.delta", "delta": "Hello"}
        await self._heard(provider.on_transcription, lambda: self.opened[index].push(delta))


class _PolicyViolationError(Exception):
    """A close Gemini gives no retry: its ``code`` is 1008."""

    code = 1008


class _GeminiLive:
    """A Gemini Live session that says nothing until it closes."""

    def __init__(self) -> None:
        self.closed = False
        self.said: asyncio.Queue[Any] = asyncio.Queue()
        self.sent: list[Any] = []

    async def send_realtime_input(self, **kwargs: Any) -> None:
        self.sent.append(kwargs)

    async def send_client_content(self, **kwargs: Any) -> None:
        self.sent.append(kwargs)

    async def send_tool_response(self, **kwargs: Any) -> None:
        self.sent.append(kwargs)

    def receive(self) -> Any:
        return self._messages()

    async def _messages(self) -> Any:
        while True:
            message = await self.said.get()
            if isinstance(message, BaseException):
                raise message
            yield message


class _GeminiContext:
    def __init__(self, wire: _GeminiWire) -> None:
        self.wire = wire
        self.live = _GeminiLive()

    async def __aenter__(self) -> _GeminiLive:
        await self.wire._through_gate()
        self.wire.opened.append(self.live)
        return self.live

    async def __aexit__(self, *exc: Any) -> None:
        await self.wire._through_close_gate()
        self.live.closed = True


class _GeminiWire(_Wire):
    kwargs = {"tools": [_TOOL]}

    def provider(self) -> RealtimeVoiceProvider:
        pytest.importorskip("google.genai", reason="google-genai not installed")
        provider = GeminiLiveProvider(api_key="test-key")
        connect = lambda model, config: _GeminiContext(self)  # noqa: E731
        provider._client = SimpleNamespace(
            aio=SimpleNamespace(live=SimpleNamespace(connect=connect))
        )
        return provider

    async def lose(self, index: int) -> None:
        self.opened[index].said.put_nowait(_PolicyViolationError("policy violation"))

    async def leave_work(self, provider: RealtimeVoiceProvider, index: int) -> None:
        await self._heard(provider.on_tool_call, lambda: self.call(index, "c1"))

    def call(self, index: int, call_id: str) -> None:
        call = SimpleNamespace(id=call_id, name="lookup", args={})
        message = SimpleNamespace(tool_call=SimpleNamespace(function_calls=[call]))
        self.opened[index].said.put_nowait(message)


class _ElevenLabsWire(_Wire):
    def provider(self) -> RealtimeVoiceProvider:
        _install_fake_sdk(self.monkeypatch)

        async def end_session(conversation: _FakeAsyncConversation) -> None:
            await self._through_close_gate()
            conversation.ended.set()

        async def say(conversation: _FakeAsyncConversation, *args: Any) -> None:
            conversation.__dict__.setdefault("said", []).append(args)

        self.monkeypatch.setattr(_FakeAsyncConversation, "end_session", end_session)
        for method in ("send_user_message", "send_contextual_update", "register_user_activity"):
            self.monkeypatch.setattr(_FakeAsyncConversation, method, say, raising=False)
        return ElevenLabsRealtimeProvider(
            ElevenLabsRealtimeConfig(api_key="xi-test-key", agent_id="agent-123")
        )

    async def connect(self, provider: RealtimeVoiceProvider, session: VoiceSession) -> None:
        """The SDK's conversation opens its socket once started: its audio
        bridge starts once through the gate."""
        count = len(_FakeAsyncConversation.instances)
        connecting = asyncio.create_task(provider.connect(session, tools=[_TOOL]))
        try:
            await until(lambda: len(_FakeAsyncConversation.instances) > count)
            conversation = _FakeAsyncConversation.instances[count]
            self.opened.append(conversation)
            await conversation.started.wait()
            await self._through_gate()
            conversation.heard = AsyncMock()
            await conversation.audio_interface.start(conversation.heard)
            await connecting
        except BaseException:
            connecting.cancel()
            raise

    def closed(self, index: int) -> bool:
        return self.opened[index].ended.is_set()

    def received(self, index: int) -> int:
        conversation = self.opened[index]
        return conversation.heard.await_count + len(conversation.__dict__.get("said", []))

    async def lose(self, index: int) -> None:
        """The service ends the conversation, which the SDK reports."""
        self.opened[index].ended.set()
        await self.opened[index].callback_end_session()

    async def leave_work(self, provider: RealtimeVoiceProvider, index: int) -> None:
        """The agent calls a client tool, whose SDK handler waits."""
        handler = self.opened[index].client_tools.handlers["lookup"]

        def call() -> None:
            waiting = asyncio.ensure_future(handler({"tool_call_id": "c1"}))
            # Its disconnect fails the call: what the handler raises is read.
            waiting.add_done_callback(lambda task: task.cancelled() or task.exception())

        await self._heard(provider.on_tool_call, call)


class _DeepgramSocket(_DeepgramFakeWS):
    def __init__(self, wire: _Wire) -> None:
        super().__init__()
        self.wire = wire

    async def close(self) -> None:
        await self.wire._through_close_gate()
        await super().close()


class _DeepgramWire(_Wire):
    def provider(self) -> RealtimeVoiceProvider:
        provider = DeepgramAgentProvider(DeepgramAgentConfig(api_key=SecretStr("dg-key")))
        provider._import_websockets = lambda: SimpleNamespace(connect=self._open)
        return provider

    async def _open(self, *args: Any, **kwargs: Any) -> _DeepgramFakeWS:
        await self._through_gate()
        self.opened.append(_DeepgramSocket(self))
        return self.opened[-1]

    async def lose(self, index: int) -> None:
        self.opened[index].finish()

    async def leave_work(self, provider: RealtimeVoiceProvider, index: int) -> None:
        await self._heard(provider.on_tool_call, lambda: self.call(index, "c1"))

    def call(self, index: int, call_id: str) -> None:
        function = {"id": call_id, "name": "lookup", "arguments": "{}", "client_side": True}
        self.opened[index].push(
            json.dumps({"type": "FunctionCallRequest", "functions": [function]})
        )


class _AnamSession:
    """An Anam session: its audio frames are queued by the test; it shows
    no video."""

    def __init__(self) -> None:
        self.closed = False
        self.audio: asyncio.Queue[Any] = asyncio.Queue()
        self.sent: list[Any] = []

    def send_user_audio(self, audio: bytes, sample_rate: int, num_channels: int) -> None:
        self.sent.append(audio)

    async def send_message(self, content: str) -> None:
        self.sent.append(content)

    async def talk(self, content: str) -> None:
        self.sent.append(content)

    async def interrupt(self) -> None:
        self.sent.append("interrupt")

    async def _frames(self) -> Any:
        while (frame := await self.audio.get()) is not _ENDED:
            if isinstance(frame, BaseException):
                raise frame
            yield frame

    async def _nothing(self) -> Any:
        await asyncio.Event().wait()
        yield None

    def audio_frames(self) -> Any:
        return self._frames()

    def video_frames(self) -> Any:
        return self._nothing()


class _AnamContext:
    def __init__(self, wire: _AnamWire) -> None:
        self.wire = wire
        self.session: _AnamSession | None = None

    async def __aenter__(self) -> _AnamSession:
        await self.wire._through_gate()
        self.session = _AnamSession()
        self.wire.opened.append(self.session)
        return self.session

    async def __aexit__(self, *exc: Any) -> None:
        assert self.session is not None
        await self.wire._through_close_gate()
        self.session.closed = True
        self.session.audio.put_nowait(_ENDED)


class _AnamWire(_Wire):
    def provider(self) -> RealtimeVoiceProvider:
        client = SimpleNamespace(connect=lambda: _AnamContext(self))
        anam = SimpleNamespace(
            AnamClient=lambda **kwargs: client,
            PersonaConfig=lambda **kwargs: SimpleNamespace(**kwargs),
        )
        self.monkeypatch.setattr(anam_realtime, "_anam_mod", anam)
        return anam_realtime.AnamRealtimeProvider(AnamConfig(api_key="ak-test", persona_id="p1"))

    async def lose(self, index: int) -> None:
        self.opened[index].audio.put_nowait(ConnectionError("WebRTC connection lost"))

    def respond(self, index: int) -> None:
        """The avatar starts to speak: a frame the provider cannot decode
        still opens its response."""
        self.opened[index].audio.put_nowait(SimpleNamespace())

    async def leave_work(self, provider: RealtimeVoiceProvider, index: int) -> None:
        """A response opens, which its disconnect ends."""
        await self._heard(provider.on_response_start, lambda: self.respond(index))

    def provoke(self, index: int) -> None:
        """Connection *index* runs a callback: it opens a response."""
        self.respond(index)


class _AnamTrackEndedWire(_AnamWire):
    async def lose(self, index: int) -> None:
        """The audio track ends: the SDK ends the stream of its frames."""
        self.opened[index].audio.put_nowait(_ENDED)


class _PersonaPlexSocket:
    """A PersonaPlex server that shakes hands, then says what the test queues."""

    def __init__(self, wire: _Wire) -> None:
        self.wire = wire
        self.closed = False
        self.said: asyncio.Queue[Any] = asyncio.Queue()
        self.sent: list[bytes] = []

    async def recv(self) -> bytes:
        return b"\x00"

    async def send(self, data: bytes) -> None:
        self.sent.append(data)

    async def close(self) -> None:
        await self.wire._through_close_gate()
        self.closed = True
        self.said.put_nowait(_ENDED)

    def __aiter__(self) -> _PersonaPlexSocket:
        return self

    async def __anext__(self) -> bytes:
        message = await self.said.get()
        if message is _ENDED:
            raise StopAsyncIteration
        if isinstance(message, BaseException):
            raise message
        return message


class _PersonaPlexWire(_Wire):
    def provider(self) -> RealtimeVoiceProvider:
        opus = SimpleNamespace(
            OpusStreamWriter=lambda rate: SimpleNamespace(append_pcm=lambda pcm: b"\x01"),
            OpusStreamReader=lambda rate: SimpleNamespace(),
        )
        self.monkeypatch.setitem(sys.modules, "sphn", opus)
        self.monkeypatch.setattr("websockets.connect", self._open)
        return PersonaPlexRealtimeProvider(server_url="ws://localhost:1/api/chat")

    async def _open(self, *args: Any, **kwargs: Any) -> _PersonaPlexSocket:
        await self._through_gate()
        self.opened.append(_PersonaPlexSocket(self))
        return self.opened[-1]

    async def lose(self, index: int) -> None:
        self.opened[index].said.put_nowait(ConnectionError("connection reset"))

    def respond(self, index: int) -> None:
        """The model starts to say a word."""
        self.opened[index].said.put_nowait(b"\x02Hello")

    async def leave_work(self, provider: RealtimeVoiceProvider, index: int) -> None:
        """A response opens, which its disconnect ends."""
        await self._heard(provider.on_response_start, lambda: self.respond(index))

    def provoke(self, index: int) -> None:
        """Connection *index* runs a callback: it reports a server error."""
        self.opened[index].said.put_nowait(b"\x05overloaded")


class _PersonaPlexClosedWire(_PersonaPlexWire):
    async def lose(self, index: int) -> None:
        """The server closes the socket cleanly."""
        self.opened[index].said.put_nowait(_ENDED)


class _MockWire(_Wire):
    """The mock connects at once: it has no connecting state to refuse."""

    def provider(self) -> RealtimeVoiceProvider:
        return MockRealtimeProvider()

    async def connect(self, provider: RealtimeVoiceProvider, session: VoiceSession) -> None:
        await provider.connect(session)
        self.opened.append(session)

    def closed(self, index: int) -> bool:
        return self.opened[index].state == VoiceSessionState.ENDED

    def received(self, index: int) -> int:
        return 0


_CONNECTING = [
    pytest.param(_OpenAIWire, id="openai"),
    pytest.param(_XAIWire, id="xai"),
    pytest.param(_OpenAILiveWire, id="openai-live"),
    pytest.param(_GeminiWire, id="gemini"),
    pytest.param(_ElevenLabsWire, id="elevenlabs"),
    pytest.param(_DeepgramWire, id="deepgram"),
    pytest.param(_AnamWire, id="anam"),
    pytest.param(_PersonaPlexWire, id="personaplex"),
]


async def _refused(provider: RealtimeVoiceProvider, session: VoiceSession, wire: _Wire) -> None:
    """Connect *session*, which the provider refuses at once."""
    with pytest.raises(RuntimeError, match=_REFUSED) as refused:
        await asyncio.wait_for(provider.connect(session, **wire.kwargs), timeout=1.0)
    assert isinstance(refused.value, ValueError)
    assert isinstance(refused.value, RoomKitError)
    assert refused.value.args[0].startswith(f"{provider.name}: session id 's1' ")


@pytest.mark.parametrize("same_session", [False, True], ids=["new-session", "same-session"])
@pytest.mark.parametrize("make", [*_CONNECTING, pytest.param(_MockWire, id="mock")])
async def test_a_connect_of_a_connected_session_id_is_refused(
    make: type[_Wire], same_session: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    wire = make(monkeypatch)
    provider = wire.provider()
    first = _session()
    await wire.connect(provider, first)

    await _refused(provider, first if same_session else _session(), wire)

    assert len(wire.opened) == 1 and not wire.closed(0)
    assert first.state == VoiceSessionState.ACTIVE
    await provider.disconnect(first)
    # The connection's teardown frees the id.
    second = _session()
    await wire.connect(provider, second)
    assert second.state == VoiceSessionState.ACTIVE and len(wire.opened) == 2
    await provider.disconnect(second)


@pytest.mark.parametrize("outcome", ["connects", "is-cancelled"])
@pytest.mark.parametrize("make", _CONNECTING)
async def test_a_connect_of_a_connecting_session_id_is_refused(
    make: type[_Wire], outcome: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    wire = make(monkeypatch)
    provider = wire.provider()
    wire.gate.clear()
    first = _session()
    connecting = asyncio.create_task(wire.connect(provider, first))
    await until(lambda: wire.waiting == 1)

    await _refused(provider, _session(), wire)

    if outcome == "connects":
        wire.gate.set()
        await connecting
        assert first.state == VoiceSessionState.ACTIVE
        await provider.disconnect(first)
    else:
        connecting.cancel()
        await asyncio.wait([connecting])
        wire.gate.set()
    assert wire.waiting == 1, "the refused connect opened a connection"
    # A connect that ended, connected or cancelled, frees the id.
    second = _session()
    await wire.connect(provider, second)
    assert second.state == VoiceSessionState.ACTIVE
    await provider.disconnect(second)


@pytest.mark.parametrize("same_session", [False, True], ids=["new-session", "same-session"])
@pytest.mark.parametrize(
    "make",
    [
        *_CONNECTING,
        pytest.param(_AnamTrackEndedWire, id="anam-track-ended"),
        pytest.param(_PersonaPlexClosedWire, id="personaplex-closed-cleanly"),
    ],
)
async def test_a_connect_after_a_loss_is_accepted(
    make: type[_Wire], same_session: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The application hears of a loss with the session ended and its id
    free: its error callback connects the session again."""
    wire = make(monkeypatch)
    provider = wire.provider()
    lost = _session()
    await wire.connect(provider, lost)
    again = lost if same_session else _session()
    heard: list[tuple[VoiceSession, VoiceSessionState]] = []
    connected: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    async def connect_again(session: VoiceSession, code: str, message: str) -> None:
        heard.append((session, session.state))
        if same_session:
            session.renegotiate()
        try:
            await wire.connect(provider, again)
        except Exception as exc:
            connected.set_exception(exc)
        else:
            connected.set_result(None)

    provider.on_error(connect_again)
    await wire.lose(0)
    await asyncio.wait_for(connected, timeout=1.0)

    assert heard == [(lost, VoiceSessionState.ENDED)]
    assert again.state == VoiceSessionState.ACTIVE
    assert len(wire.opened) == 2 and wire.closed(0) and not wire.closed(1)
    await provider.disconnect(again)
    assert wire.closed(1)


@pytest.mark.parametrize("same_session", [False, True], ids=["new-session", "same-session"])
@pytest.mark.parametrize(
    "make",
    [pytest.param(_AnamWire, id="anam"), pytest.param(_PersonaPlexWire, id="personaplex")],
)
async def test_a_session_connected_again_as_its_lost_connection_ends_is_kept(
    make: type[_AnamWire | _PersonaPlexWire],
    same_session: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The loss of a connection ends its open response, whose callback may
    connect the session again: the teardown then leaves that session
    connected, and reports no loss for it."""
    wire = make(monkeypatch)
    provider = wire.provider()
    lost = _session()
    await wire.connect(provider, lost)
    again = lost if same_session else _session()
    started = asyncio.Event()
    provider.on_response_start(lambda session: started.set())
    errors: list[VoiceSession] = []
    provider.on_error(lambda session, code, message: errors.append(session))
    teardown: list[asyncio.Task[Any] | None] = []

    async def connect_again(session: VoiceSession) -> None:
        teardown.append(asyncio.current_task())
        await wire.connect(provider, again)

    provider.on_response_end(connect_again)
    wire.respond(0)
    await started.wait()
    await wire.lose(0)
    await until(lambda: bool(teardown))
    [task] = teardown
    assert task is not None
    await asyncio.wait([task])

    assert again.state == VoiceSessionState.ACTIVE
    assert len(wire.opened) == 2 and wire.closed(0) and not wire.closed(1)
    if same_session:
        assert errors == []
    else:
        assert errors == [lost] and lost.state == VoiceSessionState.ENDED
    await provider.disconnect(again)
    assert wire.closed(1)


@pytest.mark.parametrize(
    "make",
    [pytest.param(_AnamWire, id="anam"), pytest.param(_PersonaPlexWire, id="personaplex")],
)
async def test_a_connection_disconnected_from_its_own_callback_is_not_lost(
    make: type[_AnamWire | _PersonaPlexWire], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The application hangs up from a callback the connection runs, then
    connects the session again under its id. The old connection's stream
    ends once closed: that is no loss to report, and the id stays the new
    connection's."""
    wire = make(monkeypatch)
    provider = wire.provider()
    old, new = _session(), _session()
    await wire.connect(provider, old)
    teardown: list[asyncio.Task[Any] | None] = []
    heard_after: list[tuple[Any, ...]] = []

    async def hang_up_and_call_again(session: VoiceSession, *heard: Any) -> None:
        if teardown:
            heard_after.append((session, *heard))
            return
        teardown.append(asyncio.current_task())
        await provider.disconnect(session)
        await wire.connect(provider, new)

    provider.on_response_start(hang_up_and_call_again)
    provider.on_error(hang_up_and_call_again)
    wire.provoke(0)
    await until(lambda: bool(teardown))
    [task] = teardown
    assert task is not None
    await asyncio.wait([task])

    assert heard_after == []
    assert old.state == VoiceSessionState.ENDED and new.state == VoiceSessionState.ACTIVE
    assert wire.closed(0) and not wire.closed(1)
    await _refused(provider, _session(), wire)
    await provider.disconnect(new)


def _stale_disconnect_cases() -> list[Any]:
    cases = []
    for wire in _CONNECTING:
        [make] = wire.values
        for ending in ("lost", "disconnected"):
            for new in ("connected", "connecting"):
                cases.append(pytest.param(make, ending, new, id=f"{wire.id}-{ending}-{new}"))
    cases.append(pytest.param(_MockWire, "disconnected", "connected", id="mock"))
    return cases


@pytest.mark.parametrize(("make", "ending", "new_connection"), _stale_disconnect_cases())
async def test_a_stale_disconnect_spares_the_newer_connection(
    make: type[_Wire], ending: str, new_connection: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The old session's connection is gone, lost or disconnected, and a new
    session object connects under its id: the old one's disconnect, a stale
    handle's, ends no connection but its own (RMK-2510)."""
    wire = make(monkeypatch)
    provider = wire.provider()
    old, new = _session(), _session()
    await wire.connect(provider, old)
    if ending == "lost":
        lost = asyncio.Event()
        provider.on_error(lambda session, code, message: lost.set())
        await wire.lose(0)
        await asyncio.wait_for(lost.wait(), timeout=1.0)
    else:
        await provider.disconnect(old)
    connecting = asyncio.create_task(wire.connect(provider, new))
    if new_connection == "connecting":
        wire.gate.clear()
        await until(lambda: wire.waiting == 2)
    else:
        await connecting

    await provider.disconnect(old)

    wire.gate.set()
    await asyncio.wait_for(connecting, timeout=1.0)
    assert old.state == VoiceSessionState.ENDED and new.state == VoiceSessionState.ACTIVE
    assert len(wire.opened) == 2 and not wire.closed(1)
    await _refused(provider, _session(), wire)
    await provider.disconnect(new)
    assert wire.closed(1)


@pytest.mark.parametrize("same_session", [False, True], ids=["new-session", "same-session"])
@pytest.mark.parametrize("make", _CONNECTING)
async def test_a_session_connected_again_while_its_disconnect_closes_stays_connected(
    make: type[_Wire], same_session: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The application connects the session again, the same object or a new
    one, while its disconnect closes the old connection (OpenAI Live's waits
    for the answer to its session.close): the id is free by then (RMK-2501),
    and the disconnect leaves the session connected again as it is
    (RMK-2510)."""
    wire = make(monkeypatch)
    provider = wire.provider()
    old = _session()
    again = old if same_session else _session()
    await wire.connect(provider, old)
    wire.close_gate.clear()
    disconnecting = asyncio.create_task(provider.disconnect(old))
    await until(lambda: wire.closing == 1)

    if again.state == VoiceSessionState.ENDED:
        again.renegotiate()
    await wire.connect(provider, again)
    wire.close_gate.set()
    await asyncio.wait_for(disconnecting, timeout=1.0)

    assert again.state == VoiceSessionState.ACTIVE
    if not same_session:
        assert old.state == VoiceSessionState.ENDED
    assert wire.closed(0) and not wire.closed(1)
    await _refused(provider, _session(), wire)
    await provider.disconnect(again)
    assert wire.closed(1)


@pytest.mark.parametrize("same_session", [False, True], ids=["new-session", "same-session"])
@pytest.mark.parametrize("make", _CONNECTING)
async def test_a_session_connected_again_as_its_disconnect_tells_what_it_leaves_stays_connected(
    make: type[_Wire], same_session: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A disconnect tells the application what its connection leaves: the
    calls it abandons, the response it ends, the last words. Its id is free
    by then (RMK-2501): a callback told of it connects the session again,
    the same object or a new one, and the disconnect leaves that connection
    as it is."""
    wire = make(monkeypatch)
    provider = wire.provider()
    old = _session()
    again = old if same_session else _session()
    await wire.connect(provider, old)
    await wire.leave_work(provider, 0)
    connected: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    async def connect_again(session: VoiceSession, *heard: Any) -> None:
        if session is not old or connected.done():
            return
        if again.state == VoiceSessionState.ENDED:
            again.renegotiate()
        try:
            await wire.connect(provider, again)
        except Exception as exc:
            connected.set_exception(exc)
        else:
            connected.set_result(None)

    provider.on_tool_call_cancelled(connect_again)
    provider.on_response_end(connect_again)
    provider.on_transcription(
        lambda session, text, role, final: connect_again(session) if final else None
    )
    await asyncio.wait_for(provider.disconnect(old), timeout=1.0)
    await asyncio.wait_for(connected, timeout=1.0)

    assert again.state == VoiceSessionState.ACTIVE
    if not same_session:
        assert old.state == VoiceSessionState.ENDED
    assert wire.closed(0) and not wire.closed(1)
    await _refused(provider, _session(), wire)
    await provider.disconnect(again)
    assert wire.closed(1)


# Each call a session makes on its provider's connection, after connect().
_STALE_CALLS: dict[str, Any] = {
    "send_audio": lambda provider, session: provider.send_audio(session, b"\x00\x00" * 480),
    "inject_text": lambda provider, session: provider.inject_text(session, "Hello"),
    "interrupt": lambda provider, session: provider.interrupt(session),
    "send_event": lambda provider, session: provider.send_event(session, {"type": "ping"}),
    "truncate_audio": lambda provider, session: provider.truncate_audio(session, 10),
    "send_activity_start": lambda provider, session: provider.send_activity_start(session),
    "send_activity_end": lambda provider, session: provider.send_activity_end(session),
    "start_audio_stream": lambda provider, session: provider.start_audio_stream(session),
    "reconfigure": lambda provider, session: provider.reconfigure(session, system_prompt="Hi"),
}


@pytest.mark.parametrize("call", list(_STALE_CALLS))
@pytest.mark.parametrize("make", _CONNECTING)
async def test_a_stale_session_s_call_reaches_not_the_newer_connection(
    make: type[_Wire], call: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A provider acts on the connection of the session object it is handed
    (RMK-2521): once a new session object holds the id, a call on the old one
    goes out on no connection, as on a session not connected."""
    wire = make(monkeypatch)
    provider = wire.provider()
    old, new = _session(), _session()
    await wire.connect(provider, old)
    await provider.disconnect(old)
    await wire.connect(provider, new)
    before = wire.received(1)

    try:
        outcome = await asyncio.wait_for(_STALE_CALLS[call](provider, old), timeout=1.0)
    except (NotImplementedError, RuntimeError):
        # The call unsupported, or refused: reconfigure() connects the old
        # session again by default, under an id in use.
        outcome = None

    assert wire.received(1) == before
    if isinstance(outcome, VoiceInjectionResult):
        assert outcome.status == "not_sent"
    # The old session stays ended: a reconfigure that could not connect it
    # again leaves it so (RMK-2541).
    assert old.state == VoiceSessionState.ENDED
    assert new.state == VoiceSessionState.ACTIVE and not wire.closed(1)
    await provider.disconnect(new)


@pytest.mark.parametrize("again", ["from-its-callback", "after"])
@pytest.mark.parametrize(
    "make",
    [
        pytest.param(_OpenAIWire, id="openai"),
        pytest.param(_XAIWire, id="xai"),
        pytest.param(_GeminiWire, id="gemini"),
        pytest.param(_DeepgramWire, id="deepgram"),
    ],
)
async def test_a_call_a_retired_connection_still_reads_reaches_no_session(
    make: type[_Wire], again: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RMK-2521: the application hangs up from a call's callback, which runs
    in the receive loop: the disconnect cannot stop that loop, whose socket
    still holds a call it received before its close. That call is told to
    no session and booked on no connection, whether the session connects
    again from the callback or after it."""
    wire = make(monkeypatch)
    provider = wire.provider()
    old, new = _session(), _session()
    told: list[tuple[str, str]] = []
    cancelled: list[tuple[str, list[str]]] = []
    old_loop: list[asyncio.Task[Any] | None] = []

    async def hang_up(session: VoiceSession, call_id: str, name: str, arguments: Any) -> None:
        told.append(("old" if session is old else "new", call_id))
        if call_id == "c1":
            old_loop.append(asyncio.current_task())
            wire.call(0, "c2")  # type: ignore[attr-defined]
            await provider.disconnect(session)
            if again == "from-its-callback":
                await wire.connect(provider, new)

    provider.on_tool_call(hang_up)
    provider.on_tool_call_cancelled(
        lambda session, ids: cancelled.append(("old" if session is old else "new", list(ids)))
    )
    await wire.connect(provider, old)
    wire.call(0, "c1")  # type: ignore[attr-defined]
    await until(lambda: bool(old_loop))
    [loop] = old_loop
    assert loop is not None
    await asyncio.wait_for(asyncio.wait([loop]), timeout=1.0)
    if again == "after":
        await wire.connect(provider, new)

    assert told == [("old", "c1")]
    assert not provider._holds_tool_call(new, "c2")
    await provider.disconnect(new)
    assert [ids for who, ids in cancelled if who == "new"] == []
