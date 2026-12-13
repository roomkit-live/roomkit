"""A realtime pipeline running at its own rate hands the provider its rate back.

A pipeline whose contract runs its stages at 16 kHz (a diarization model's
rate, say) emits processed frames at 16 kHz.  The channel must deliver them
at the provider's input rate (Section 12.4: the pipeline normalizes the
format for the provider), not forward 16 kHz bytes as 24 kHz audio.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable

import numpy as np
import pytest
from benchmarks.media import resample as figures

from roomkit.channels.realtime_voice import RealtimeVoiceChannel
from roomkit.voice.pipeline.config import AudioFormat, AudioPipelineConfig, AudioPipelineContract
from roomkit.voice.realtime.mock import MockRealtimeProvider, MockRealtimeTransport

# 20 ms of 16-bit mono PCM.
_FRAME_24K = b"\x10\x00" * 480
_BYTES_PER_20MS_24K = 960
_BYTES_PER_20MS_16K = 640


def _channel(
    provider: MockRealtimeProvider, transport: MockRealtimeTransport
) -> RealtimeVoiceChannel:
    contract = AudioPipelineContract(
        transport_inbound_format=AudioFormat(sample_rate=24000),
        transport_outbound_format=AudioFormat(sample_rate=24000),
        internal_format=AudioFormat(sample_rate=16000),
    )
    return RealtimeVoiceChannel(
        "rt-rate",
        provider=provider,
        transport=transport,
        input_sample_rate=24000,
        output_sample_rate=24000,
        pipeline=AudioPipelineConfig(contract=contract),
    )


async def _sent_bytes(provider: MockRealtimeProvider, session_id: str, frames: int) -> int:
    for _ in range(200):
        sent = sum(len(audio) for sid, audio in provider.sent_audio if sid == session_id)
        if sent >= frames * _BYTES_PER_20MS_16K:
            await asyncio.sleep(0.02)  # let any in-flight resample land
            break
        await asyncio.sleep(0.005)
    return sum(len(audio) for sid, audio in provider.sent_audio if sid == session_id)


async def test_a_16khz_pipeline_reaches_a_24khz_provider_at_24khz() -> None:
    provider = MockRealtimeProvider()
    transport = MockRealtimeTransport()
    channel = _channel(provider, transport)
    session = await channel.start_session("room-1", "user-1", "conn")

    for _ in range(10):
        await transport.simulate_client_audio(session, _FRAME_24K)
    sent = await _sent_bytes(provider, session.id, 10)

    # 200 ms of audio at 24 kHz: within a frame's worth of resampler slack.
    assert abs(sent - 10 * _BYTES_PER_20MS_24K) <= _BYTES_PER_20MS_24K, sent
    await channel.end_session(session)


async def test_frames_held_during_the_handshake_reach_the_provider_at_its_rate() -> None:
    connecting = asyncio.Event()
    release = asyncio.Event()
    captured: list = []

    class SlowProvider(MockRealtimeProvider):
        async def connect(self, session, **kwargs):  # type: ignore[no-untyped-def]
            captured.append(session)
            connecting.set()
            await release.wait()
            await super().connect(session, **kwargs)

    provider = SlowProvider()
    transport = MockRealtimeTransport()
    channel = _channel(provider, transport)
    start = asyncio.create_task(channel.start_session("room-1", "user-1", "conn"))
    await connecting.wait()

    for _ in range(5):
        await transport.simulate_client_audio(captured[0], _FRAME_24K)
    for _ in range(200):  # the pipeline processes them into the pre-connect buffer
        if len(channel._preconnect_audio.get(captured[0].id, [])) >= 5:
            break
        await asyncio.sleep(0.005)
    release.set()
    session = await start
    sent = await _sent_bytes(provider, session.id, 5)

    assert abs(sent - 5 * _BYTES_PER_20MS_24K) <= _BYTES_PER_20MS_24K, sent
    await channel.end_session(session)


def _loud_24k(frames: int) -> bytes:
    """A 440 Hz tone at 24 kHz, loud, *frames* of 20 ms."""
    n = 480 * frames
    return b"".join(
        int(20000 * math.sin(2 * math.pi * 440 * i / 24000)).to_bytes(2, "little", signed=True)
        for i in range(n)
    )


async def _quiet_reply_after(cut: bool, converter: str) -> bytes:
    """A loud reply, ended or cut by the caller, then a silent one: what the
    transport receives of the silent one, taken from 24 kHz to 8 kHz by the
    pipeline, or by the session's own conversion when there is none."""
    provider = MockRealtimeProvider()
    transport = MockRealtimeTransport()
    contract = AudioPipelineContract(transport_outbound_format=AudioFormat(sample_rate=8000))
    by_pipeline = converter == "pipeline"
    channel = RealtimeVoiceChannel(
        "rt-tail",
        provider=provider,
        transport=transport,
        input_sample_rate=24000,
        output_sample_rate=24000,
        transport_sample_rate=None if by_pipeline else 8000,
        pipeline=AudioPipelineConfig(contract=contract) if by_pipeline else None,
    )
    session = await channel.start_session("room-1", "user-1", "conn")

    await provider.simulate_response_start(session)
    await provider.simulate_audio(session, _loud_24k(3))
    await _until(lambda: len(transport.sent_audio) == 1)
    if cut:
        await provider.simulate_speech_start(session)  # a barge-in
        await provider.simulate_speech_end(session)
    else:
        await provider.simulate_response_end(session)
    await provider.simulate_response_start(session)
    await provider.simulate_audio(session, b"\x00\x00" * 480)
    # 20 ms at 8 kHz: the silent reply, after the loud one's flushed end, if any.
    await _until(lambda: any(len(audio) == 320 for _, audio in transport.sent_audio))
    await channel.end_session(session)
    return next(audio for _, audio in transport.sent_audio if len(audio) == 320)


async def _until(predicate: Callable[[], bool]) -> None:
    for _ in range(400):
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("never reached")


@pytest.mark.parametrize("converter", ["pipeline", "session"])
@pytest.mark.parametrize("cut", [False, True], ids=["ended", "cut"])
async def test_a_response_does_not_open_with_the_end_of_the_one_before(
    cut: bool, converter: str
) -> None:
    quiet = await _quiet_reply_after(cut, converter)
    opening = max(
        abs(int.from_bytes(quiet[i : i + 2], "little", signed=True))
        for i in range(0, len(quiet), 2)
    )
    assert opening == 0


# The rates a realtime session converts between on its own, no pipeline: a
# caller's transport (telephony, WebRTC) to the provider's 16 or 24 kHz, and
# the provider's 24 kHz back to the transport. The thresholds are the pipeline
# default's (RMK-2029), which the session's conversion meets too (RMK-2283).
_INBOUND_PAIRS = [(8000, 16000), (8000, 24000), (48000, 24000), (48000, 16000)]
_OUTBOUND_PAIRS = [(24000, 8000), (24000, 16000), (24000, 48000)]


def _tone_chunks(rate: int, hz: float) -> list[bytes]:
    pcm = np.rint(figures.AMPLITUDE * np.sin(2 * np.pi * hz * np.arange(rate) / rate))
    data = pcm.astype(np.int16).tobytes()
    step = 2 * rate // figures.FRAMES_PER_SECOND
    return [data[i : i + step] for i in range(0, len(data) - step + 1, step)]


def _settled(chunks: list[bytes]) -> np.ndarray:
    return figures.settled([np.frombuffer(c, dtype=np.int16).astype(np.float64) for c in chunks])


async def _heard_by_the_provider(
    chunks: list[bytes], transport_rate: int, rate: int
) -> np.ndarray:
    """What a provider taking *rate* hears of a caller's *chunks* at *transport_rate*."""
    provider, transport = MockRealtimeProvider(), MockRealtimeTransport()
    channel = RealtimeVoiceChannel(
        "rt-in",
        provider=provider,
        transport=transport,
        input_sample_rate=rate,
        output_sample_rate=24000,
        transport_sample_rate=transport_rate,
    )
    session = await channel.start_session("room-1", "user-1", "conn")
    for chunk in chunks:
        await transport.simulate_client_audio(session, chunk)
    expected = len(chunks) * 2 * rate // figures.FRAMES_PER_SECOND
    await _until(lambda: sum(len(a) for _, a in provider.sent_audio) >= expected)
    await channel.end_session(session)
    return _settled([audio for _, audio in provider.sent_audio])


async def _heard_by_the_caller(chunks: list[bytes], rate: int, transport_rate: int) -> np.ndarray:
    """What a caller at *transport_rate* hears of a provider's *chunks* at *rate*."""
    provider, transport = MockRealtimeProvider(), MockRealtimeTransport()
    channel = RealtimeVoiceChannel(
        "rt-out",
        provider=provider,
        transport=transport,
        input_sample_rate=16000,
        output_sample_rate=rate,
        transport_sample_rate=transport_rate,
    )
    session = await channel.start_session("room-1", "user-1", "conn")
    await provider.simulate_response_start(session)
    for chunk in chunks:
        await provider.simulate_audio(session, chunk)
    await _until(lambda: len(transport.sent_audio) >= len(chunks))
    await channel.end_session(session)
    return _settled([audio for _, audio in transport.sent_audio[: len(chunks)]])


@pytest.mark.parametrize(("transport_rate", "rate"), _INBOUND_PAIRS)
async def test_the_provider_hears_a_caller_s_tone_clean(transport_rate: int, rate: int) -> None:
    heard = await _heard_by_the_provider(
        _tone_chunks(transport_rate, figures.TONE_HZ), transport_rate, rate
    )
    assert figures.thdn_db(heard, rate, figures.TONE_HZ) <= figures.THDN_DB


@pytest.mark.parametrize(("rate", "transport_rate"), _OUTBOUND_PAIRS)
async def test_the_caller_hears_the_provider_s_tone_clean(rate: int, transport_rate: int) -> None:
    heard = await _heard_by_the_caller(_tone_chunks(rate, figures.TONE_HZ), rate, transport_rate)
    assert figures.thdn_db(heard, transport_rate, figures.TONE_HZ) <= figures.THDN_DB


@pytest.mark.parametrize(
    ("src", "dst", "inbound"),
    [(48000, 16000, True), (48000, 24000, True), (24000, 8000, False), (24000, 16000, False)],
)
async def test_a_session_leaves_out_what_the_other_side_s_rate_cannot_carry(
    src: int, dst: int, inbound: bool
) -> None:
    high = _tone_chunks(src, figures.alias_tone_hz(src, dst))
    heard = await (
        _heard_by_the_provider(high, src, dst) if inbound else _heard_by_the_caller(high, src, dst)
    )
    sent = np.frombuffer(b"".join(high), dtype=np.int16).astype(np.float64)
    assert figures.level_db(heard, sent) <= figures.ALIAS_DB


async def test_reconnect_preserves_local_detection_and_audio_rates() -> None:
    from roomkit.voice.pipeline.vad.mock import MockVADProvider

    provider = MockRealtimeProvider()
    channel = RealtimeVoiceChannel(
        "rt",
        provider=provider,
        transport=MockRealtimeTransport(),
        pipeline=AudioPipelineConfig(vad=MockVADProvider()),
        input_sample_rate=24000,
        output_sample_rate=16000,
    )
    try:
        session = await channel.start_session("room", "alice", "connection")
        await channel.reconfigure_session(session, voice="new")
        connects = [call.args for call in provider.calls if call.method == "connect"]
        assert connects[-1]["voice"] == "new"
        assert [
            (c["server_vad"], c["input_sample_rate"], c["output_sample_rate"]) for c in connects
        ] == [(False, 24000, 16000)] * 2
    finally:
        await channel.close()
