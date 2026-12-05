"""The teardown of a connection, lost or disconnected, shared by OpenAI and
xAI (RMK-2494, RMK-2499, RMK-2510).

A connection going away reports the calls it leaves to the application,
whose callback may await while the session connects again under the same id;
a disconnect also waits for its receive task to stop. The teardown then leaves
the new connection's records alone: its G.711 codec, the response it holds
open and the calls it issued stay its own.
"""

from __future__ import annotations

import asyncio
import base64
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from roomkit.providers.openai.realtime import OpenAIRealtimeProvider
from roomkit.providers.xai.realtime import XAIRealtimeProvider
from roomkit.voice.base import VoiceSession, VoiceSessionState
from tests.conference.test_conference_realtime import until
from tests.test_openai_live import _FakeWS

# Each provider at 8 kHz G.711 mu-law.
_PROVIDERS = [
    pytest.param(
        lambda: OpenAIRealtimeProvider(api_key="sk", model="gpt-realtime-2.1"),
        {"codec": "pcmu"},
        id="openai",
    ),
    pytest.param(
        lambda: XAIRealtimeProvider(api_key="xai"),
        {"audio_format_type": "audio/pcmu"},
        id="xai",
    ),
]


def _session() -> VoiceSession:
    return VoiceSession(id="s1", room_id="r1", participant_id="u1", channel_id="rt")


def _call(call_id: str) -> dict[str, Any]:
    item = {"type": "function_call", "call_id": call_id, "name": "lookup", "arguments": "{}"}
    return {"type": "response.output_item.done", "item": item}


class _SlowToStopWS(_FakeWS):
    """A socket whose read, once cancelled, ends when the test lets it: a
    disconnect waits meanwhile for its receive task to stop."""

    def __init__(self) -> None:
        super().__init__()
        self.read_cancelled, self.read_stops = asyncio.Event(), asyncio.Event()

    async def __anext__(self) -> str:
        try:
            return await super().__anext__()
        except asyncio.CancelledError:
            self.read_cancelled.set()
            await self.read_stops.wait()
            raise


@pytest.mark.parametrize(("make", "config"), _PROVIDERS)
@pytest.mark.parametrize("same_session", [False, True], ids=["new-session", "same-session"])
@pytest.mark.parametrize("ending", ["lost", "disconnected", "disconnected-as-its-read-stops"])
async def test_a_teardown_spares_a_newer_connection_of_its_id(
    make: Any, config: dict[str, Any], same_session: bool, ending: str
) -> None:
    provider = make()
    first, second = _SlowToStopWS(), _FakeWS()
    websockets = SimpleNamespace(connect=AsyncMock(side_effect=[first, second]))
    provider._import_websockets = lambda: websockets
    errors: list[VoiceSession] = []
    provider.on_error(lambda session, code, message: errors.append(session))
    reported, release = asyncio.Event(), asyncio.Event()
    cancelled: list[str] = []

    async def application_hears_the_call_cancelled(session: VoiceSession, ids: Any) -> None:
        cancelled.extend(ids)
        reported.set()
        await release.wait()

    provider.on_tool_call_cancelled(application_hears_the_call_cancelled)
    # Either the application holds the report of c1, or the old read is
    # slow to stop.
    (release if ending == "disconnected-as-its-read-stops" else first.read_stops).set()
    rates = {"input_sample_rate": 8000, "output_sample_rate": 8000}
    old = _session()
    await provider.connect(old, provider_config=config, **rates)
    first.push(_call("c1"))
    await until(lambda: provider._holds_tool_call(old, "c1"))
    if ending == "lost":
        first.end()
        teardown = None
    else:
        teardown = asyncio.create_task(provider.disconnect(old))
    if ending == "disconnected-as-its-read-stops":
        await first.read_cancelled.wait()
    else:
        await reported.wait()

    # The application connects the session again while it hears of c1, or
    # while the disconnect waits for the old read to stop.
    new = old if same_session else _session()
    await provider.connect(new, provider_config=config, **rates)
    second.push({"type": "response.created", "response": {}})
    second.push(_call("c2"))
    await until(lambda: provider._holds_tool_call(new, "c2"))
    release.set()
    first.read_stops.set()
    if teardown is not None:
        await teardown
    await until(lambda: first.closed)
    assert cancelled == ["c1"], "the new connection's call was reported cancelled"
    assert provider._holds_tool_call(new, "c2")

    await provider.send_audio(new, b"\x00\x00" * 160)
    [append] = second.of_type("input_audio_buffer.append")
    assert len(base64.b64decode(append["audio"])) == 160, "G.711 fell back to raw PCM"
    await provider.submit_tool_result(new, "c2", "{}")
    assert second.of_type("response.create") == [], "the open response was forgotten"
    second.push({"type": "response.done", "response": {"status": "completed"}})
    await until(lambda: bool(second.of_type("response.create")))

    assert new.state == VoiceSessionState.ACTIVE
    if not same_session:
        assert old.state == VoiceSessionState.ENDED
    # Only a connection lost under a session that did not connect again is
    # reported lost.
    if ending == "lost" and not same_session:
        assert len(errors) == 1 and errors[0] is old
    else:
        assert errors == []
    await provider.disconnect(new)


@pytest.mark.parametrize("again", ["from-its-callback", "after"])
@pytest.mark.parametrize(("make", "config"), _PROVIDERS)
async def test_a_call_a_retired_connection_still_reads_reaches_no_session(
    make: Any, config: dict[str, Any], again: str
) -> None:
    """RMK-2521: the application hangs up from a call's callback, which runs
    in the receive loop: the disconnect cannot stop that loop, whose socket
    still holds a call it received before its close. That call is told to
    no session and booked on no connection, whether the session connects
    again from the callback or after it."""
    provider = make()
    first, second = _FakeWS(), _FakeWS()
    websockets = SimpleNamespace(connect=AsyncMock(side_effect=[first, second]))
    provider._import_websockets = lambda: websockets
    rates = {"input_sample_rate": 8000, "output_sample_rate": 8000}
    old, new = _session(), _session()
    told: list[tuple[str, str]] = []
    old_loop: list[asyncio.Task[Any] | None] = []

    async def hang_up(session: VoiceSession, call_id: str, name: str, arguments: Any) -> None:
        told.append(("old" if session is old else "new", call_id))
        if call_id == "c1":
            old_loop.append(asyncio.current_task())
            first.push(_call("c2"))
            await provider.disconnect(session)
            if again == "from-its-callback":
                await provider.connect(new, provider_config=config, **rates)

    provider.on_tool_call(hang_up)
    await provider.connect(old, provider_config=config, **rates)
    first.push(_call("c1"))
    await until(lambda: bool(old_loop))
    [loop] = old_loop
    assert loop is not None
    await asyncio.wait_for(loop, timeout=1.0)
    if again == "after":
        await provider.connect(new, provider_config=config, **rates)

    assert told == [("old", "c1")]
    assert not provider._holds_tool_call(new, "c2")
    await provider.disconnect(new)


@pytest.mark.parametrize(("make", "config"), _PROVIDERS)
async def test_a_stale_session_s_turn_holds_not_the_newer_connection_s_continuation(
    make: Any, config: dict[str, Any]
) -> None:
    """RMK-2521: the old session's send_activity_start() marks no caller
    speaking on the connection a new session made under its id: the result
    of that connection's call still continues its response."""
    provider = make()
    first, second = _FakeWS(), _FakeWS()
    websockets = SimpleNamespace(connect=AsyncMock(side_effect=[first, second]))
    provider._import_websockets = lambda: websockets
    rates = {"input_sample_rate": 8000, "output_sample_rate": 8000}
    old, new = _session(), _session()
    await provider.connect(old, provider_config=config, **rates)
    await provider.disconnect(old)
    await provider.connect(new, provider_config=config, **rates)
    second.push({"type": "response.created", "response": {}})
    second.push(_call("c1"))
    await until(lambda: provider._holds_tool_call(new, "c1"))

    await provider.send_activity_start(old)

    await provider.submit_tool_result(new, "c1", "{}")
    second.push({"type": "response.done", "response": {"status": "completed"}})
    await until(lambda: bool(second.of_type("response.create")))
    await provider.disconnect(new)
