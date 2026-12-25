"""Outbound audio queues are bounded, inbound frames are capped.

The producer on the outbound side is a synchronous provider callback that
returns immediately by contract, so it cannot be back-pressured: if the
transport stops draining, the queue grows for as long as the provider keeps
talking — and the provider keeps billing for audio nobody will hear.
"""

from __future__ import annotations

from roomkit.channels import _realtime_audio
from roomkit.voice.realtime.ws_transport import MAX_INBOUND_AUDIO_FRAME_BYTES


class TestOutboundRealtimeQueueIsBounded:
    def test_the_bound_is_a_sane_amount_of_speech(self) -> None:
        # 20 ms per chunk — the bound should be seconds of audio, not hours.
        seconds = _realtime_audio._MAX_QUEUED_AUDIO_CHUNKS * 0.02
        assert 5 <= seconds <= 60


class TestInboundFrameCap:
    def test_the_binary_path_uses_the_same_cap_as_the_base64_path(self) -> None:
        """The cap existed, ten lines below, on the JSON path only."""
        import inspect

        from roomkit.voice.realtime import ws_transport

        src = inspect.getsource(ws_transport.WebSocketRealtimeTransport._receive_loop)
        binary_branch = src.split("data = json.loads")[0]
        assert "MAX_INBOUND_AUDIO_FRAME_BYTES" in binary_branch
        assert MAX_INBOUND_AUDIO_FRAME_BYTES > 0
