"""Channel integration with the optional FastRTC provider."""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest

pytest.importorskip("aiortc")

from roomkit_providers.voice import FastRTCRealtimeTransport


@pytest.fixture
def transport():
    return FastRTCRealtimeTransport(
        input_sample_rate=16000, output_sample_rate=24000, audio_transport="datachannel"
    )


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
