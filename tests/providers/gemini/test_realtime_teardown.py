"""The teardown of a Gemini Live connection spares a newer one of its id (RMK-2499).

A connection going away, disconnected or lost for good, reports the calls it
leaves to the application, whose callback may await while the session
connects again under the same id. The teardown then leaves what is under the
id to the new connection: its transcript, its socket, its session.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("google.genai", reason="google-genai not installed")

from roomkit.providers.gemini.realtime import GeminiLiveProvider  # noqa: E402
from roomkit.voice.base import VoiceSession, VoiceSessionState  # noqa: E402
from tests.conference.test_conference_realtime import until  # noqa: E402

_TOOL = {"name": "lookup", "description": "Look up", "parameters": {"type": "object"}}


class _PolicyViolationError(Exception):
    """A close Gemini gives no retry: its ``code`` is 1008."""

    code = 1008


class _FakeLive:
    """A Live session: its server messages are queued by the test."""

    def __init__(self) -> None:
        self.messages: asyncio.Queue[Any] = asyncio.Queue()
        self.audio: list[Any] = []
        self.receivers = 0
        self.closed = False

    async def send_realtime_input(self, **kw: Any) -> None:
        self.audio.append(kw)

    async def send_client_content(self, **kw: Any) -> None:
        pass

    async def send_tool_response(self, **kw: Any) -> None:
        pass

    def receive(self) -> Any:
        self.receivers += 1
        return self._messages()

    async def _messages(self) -> Any:
        while True:
            message = await self.messages.get()
            if isinstance(message, BaseException):
                raise message
            yield message

    def call(self, call_id: str) -> None:
        call = SimpleNamespace(id=call_id, name="lookup", args={})
        self.messages.put_nowait(SimpleNamespace(tool_call=SimpleNamespace(function_calls=[call])))

    def heard(self, text: str, *, finished: bool) -> None:
        said = SimpleNamespace(text=text, finished=finished)
        self.messages.put_nowait(
            SimpleNamespace(server_content=SimpleNamespace(input_transcription=said))
        )


class _FakeContext:
    def __init__(self, live: _FakeLive) -> None:
        self.live = live

    async def __aenter__(self) -> _FakeLive:
        return self.live

    async def __aexit__(self, *exc: Any) -> None:
        self.live.closed = True


def _provider() -> tuple[GeminiLiveProvider, list[_FakeLive]]:
    """A provider whose connections open the next fake Live session."""
    provider = GeminiLiveProvider(api_key="test-key")
    opened: list[_FakeLive] = []

    def connect(model: str, config: Any) -> _FakeContext:
        opened.append(_FakeLive())
        return _FakeContext(opened[-1])

    provider._client = SimpleNamespace(aio=SimpleNamespace(live=SimpleNamespace(connect=connect)))
    return provider, opened


def _session() -> VoiceSession:
    return VoiceSession(id="s1", room_id="r1", participant_id="u1", channel_id="rt")


@pytest.mark.parametrize("same_session", [False, True], ids=["new-session", "same-session"])
async def test_a_disconnect_spares_a_newer_connection_of_its_id(same_session: bool) -> None:
    """While the application hears the disconnected connection's call
    cancelled, the session connects again. The new connection keeps the
    words it heard, and the old socket's late message reaches nobody."""
    provider, opened = _provider()
    finals: list[str] = []
    partials: list[str] = []
    provider.on_transcription(
        lambda s, text, role, final: (finals if final else partials).append(text)
    )
    reported, release = asyncio.Event(), asyncio.Event()

    async def application_hears_the_call_cancelled(s: VoiceSession, ids: Any) -> None:
        reported.set()
        await release.wait()

    provider.on_tool_call_cancelled(application_hears_the_call_cancelled)
    old = _session()
    await provider.connect(old, tools=[_TOOL])
    first = opened[0]
    first.call("c1")
    await until(lambda: provider._holds_tool_call(old, "c1"))
    teardown = asyncio.create_task(provider.disconnect(old))
    await reported.wait()

    new = old if same_session else _session()
    await provider.connect(new, tools=[_TOOL])
    second = opened[1]
    first.heard("zzz", finished=False)
    second.heard("Hel", finished=False)
    await until(lambda: "Hel" in partials)
    release.set()
    await teardown
    second.heard("lo", finished=True)
    await until(lambda: bool(finals))

    assert finals == ["Hello"]
    assert "zzz" not in partials, "the disconnected socket's message was read"
    assert first.closed and not second.closed
    assert new.state == VoiceSessionState.ACTIVE
    if not same_session:
        assert old.state == VoiceSessionState.ENDED
    await provider.disconnect(new)


@pytest.mark.parametrize("same_session", [False, True], ids=["new-session", "same-session"])
@pytest.mark.parametrize("loss", ["ws_1008", "max_reconnects", "context_preservation_ended"])
async def test_a_connection_lost_for_good_spares_a_newer_one_of_its_id(
    loss: str, same_session: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While the application hears the lost connection's call cancelled,
    the session connects again. The lost socket closes; the new connection
    stays active and alone on its socket, and only another session, the
    lost one, is ended and reported lost."""
    provider, opened = _provider()
    monkeypatch.setattr(provider, "_MAX_RECONNECTS", 0)
    errors: list[tuple[VoiceSession, str]] = []
    provider.on_error(lambda s, code, message: errors.append((s, code)))
    reported, release = asyncio.Event(), asyncio.Event()

    async def application_hears_the_call_cancelled(s: VoiceSession, ids: Any) -> None:
        reported.set()
        await release.wait()

    provider.on_tool_call_cancelled(application_hears_the_call_cancelled)
    old = _session()
    config = {"preserve_context": True} if loss == "context_preservation_ended" else None
    await provider.connect(old, tools=[_TOOL], provider_config=config)
    first = opened[0]
    first.call("c1")
    await until(lambda: provider._holds_tool_call(old, "c1"))
    first.messages.put_nowait(
        _PolicyViolationError("policy") if loss == "ws_1008" else ConnectionError("reset")
    )
    await reported.wait()

    new = old if same_session else _session()
    await provider.connect(new, tools=[_TOOL], provider_config=config)
    second = opened[1]
    release.set()
    await until(lambda: first.closed)
    await provider.send_audio(new, b"\x00\x00" * 160)

    assert new.state == VoiceSessionState.ACTIVE
    assert len(second.audio) == 1 and second.receivers == 1 and not second.closed
    if same_session:
        assert errors == []
    else:
        assert old.state == VoiceSessionState.ENDED
        assert len(errors) == 1 and errors[0][0] is old and errors[0][1] == loss
    await provider.disconnect(new)
