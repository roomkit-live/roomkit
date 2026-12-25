"""Cancellation races across SIP call setup and realtime handshakes."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from roomkit.channels.realtime_voice import RealtimeVoiceChannel
from roomkit.voice.base import VoiceSession
from roomkit.voice.realtime.mock import MockRealtimeProvider, MockRealtimeTransport


@pytest.mark.parametrize("phase", ["accept", "provider"])
@pytest.mark.parametrize("stop", ["disconnect", "close"])
@pytest.mark.parametrize("swallow_cancel", [False, True])
async def test_realtime_handshake_cannot_outlive_transport(
    phase: str,
    stop: str,
    swallow_cancel: bool,
) -> None:
    entered = asyncio.Event()
    captured: list[VoiceSession] = []
    provider, transport = MockRealtimeProvider(), MockRealtimeTransport()
    owner = transport if phase == "accept" else provider
    method = "accept" if phase == "accept" else "connect"
    original = getattr(owner, method)

    async def blocked(session: VoiceSession, *args: Any, **kwargs: Any) -> None:
        captured.append(session)
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            if not swallow_cancel:
                raise
        await original(session, *args, **kwargs)

    setattr(owner, method, blocked)
    channel = RealtimeVoiceChannel("rt", provider=provider, transport=transport)
    start = asyncio.create_task(channel.start_session("r", "p", object()))
    await entered.wait()
    if stop == "close":
        await channel.close()
    else:
        await transport.simulate_client_disconnect(captured[0])
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(start, 1)
    assert not channel.get_room_sessions("r")
    assert not channel._connecting_sessions
    assert not channel._preconnect_audio
    assert not channel._session_spans
    assert not channel._session_tools
    assert any(c.method == "disconnect" for c in transport.calls)
    await channel.close()
