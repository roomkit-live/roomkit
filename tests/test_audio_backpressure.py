"""Outbound audio queues are bounded, inbound frames are capped.

The producer on the outbound side is a synchronous provider callback that
returns immediately by contract, so it cannot be back-pressured: if the
transport stops draining, the queue grows for as long as the provider keeps
talking — and the provider keeps billing for audio nobody will hear.
"""

from __future__ import annotations

import asyncio
import base64
import json

from roomkit_providers.voice import WebSocketRealtimeTransport
from roomkit_providers.voice._limits import MAX_INBOUND_AUDIO_FRAME_BYTES

from roomkit.channels import _realtime_audio
from roomkit.voice import VoiceSession


class TestOutboundRealtimeQueueIsBounded:
    def test_the_bound_is_a_sane_amount_of_speech(self) -> None:
        # 20 ms per chunk — the bound should be seconds of audio, not hours.
        seconds = _realtime_audio._MAX_QUEUED_AUDIO_CHUNKS * 0.02
        assert 5 <= seconds <= 60


class TestInboundFrameCap:
    async def test_the_binary_path_uses_the_same_cap_as_the_base64_path(self) -> None:
        oversized = bytes(MAX_INBOUND_AUDIO_FRAME_BYTES + 1)

        class Client:
            async def __aiter__(self):
                yield oversized
                yield json.dumps({"type": "audio", "data": base64.b64encode(oversized).decode()})
                yield b"ok"

            async def close(self) -> None:
                pass

        transport = WebSocketRealtimeTransport()
        session = VoiceSession(id="s", room_id="room", participant_id="user", channel_id="audio")
        audio: list[bytes] = []
        done = asyncio.Event()
        transport.on_audio_received(lambda _, block: audio.append(block))
        transport.on_client_disconnected(lambda _: done.set())
        try:
            await transport.accept(session, Client())
            await asyncio.wait_for(done.wait(), timeout=2)
            assert audio == [b"ok"]
        finally:
            await transport.close()
