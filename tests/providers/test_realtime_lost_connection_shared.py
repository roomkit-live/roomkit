"""The teardown of a connection, lost or disconnected, shared by OpenAI and
xAI (RMK-2494, RMK-2499).

A connection going away reports the calls it leaves to the application,
whose callback may await while the session connects again under the same id.
The teardown then leaves the new connection's records alone: its G.711 codec
and the response it holds open stay its own.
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


@pytest.mark.parametrize(("make", "config"), _PROVIDERS)
@pytest.mark.parametrize("same_session", [False, True], ids=["new-session", "same-session"])
@pytest.mark.parametrize("ending", ["lost", "disconnected"])
async def test_a_teardown_spares_a_newer_connection_of_its_id(
    make: Any, config: dict[str, Any], same_session: bool, ending: str
) -> None:
    provider = make()
    first, second = _FakeWS(), _FakeWS()
    websockets = SimpleNamespace(connect=AsyncMock(side_effect=[first, second]))
    provider._import_websockets = lambda: websockets
    errors: list[VoiceSession] = []
    provider.on_error(lambda session, code, message: errors.append(session))
    reported, release = asyncio.Event(), asyncio.Event()

    async def application_hears_the_call_cancelled(session: VoiceSession, ids: Any) -> None:
        reported.set()
        await release.wait()

    provider.on_tool_call_cancelled(application_hears_the_call_cancelled)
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
    await reported.wait()

    # The application connects the session again while it hears of c1.
    new = old if same_session else _session()
    await provider.connect(new, provider_config=config, **rates)
    second.push({"type": "response.created", "response": {}})
    second.push(_call("c2"))
    await until(lambda: provider._holds_tool_call(new, "c2"))
    release.set()
    if teardown is not None:
        await teardown
    await until(lambda: first.closed)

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
