"""Tests for pluggable resampler providers."""

from __future__ import annotations

import asyncio
import struct
from collections.abc import AsyncIterator, Awaitable, Callable

import numpy as np
import pytest
from benchmarks.media import resample as figures

from roomkit import RoomKit, VoiceChannel
from roomkit.voice.audio_frame import AudioFrame
from roomkit.voice.backends.mock import MockVoiceBackend
from roomkit.voice.base import AudioChunk, VoiceSession
from roomkit.voice.pipeline import (
    AudioFormat,
    AudioPipeline,
    AudioPipelineConfig,
    AudioPipelineContract,
)
from roomkit.voice.pipeline.resampler import ResamplerProvider, SincResamplerProvider
from roomkit.voice.pipeline.resampler.linear import LinearResamplerProvider
from roomkit.voice.pipeline.resampler.mock import MockResamplerProvider
from roomkit.voice.pipeline.vad.mock import MockVADProvider
from roomkit.voice.tts.base import TTSProvider

# These exercise one stream's conversions; isolation between streams is the
# subject of tests/voice/pipeline/test_stream_conformance.py.
STREAM = "s1"


def _frame(
    data: bytes = b"\x00\x00",
    rate: int = 16000,
    channels: int = 1,
    width: int = 2,
) -> AudioFrame:
    return AudioFrame(data=data, sample_rate=rate, channels=channels, sample_width=width)


# ---------------------------------------------------------------------------
# LinearResamplerProvider
# ---------------------------------------------------------------------------


class TestLinearResamplerProvider:
    def test_name(self):
        assert LinearResamplerProvider().name == "linear"

    def test_noop_when_format_matches(self):
        """Returns the exact same frame object when no conversion is needed."""
        provider = LinearResamplerProvider()
        frame = _frame(b"\x01\x00\x02\x00")
        result = provider.resample(frame, 16000, 1, 2, STREAM)
        assert result is frame

    def test_stereo_to_mono(self):
        """Stereo -> mono averages L+R channels."""
        provider = LinearResamplerProvider()
        # 2 stereo frames: (100, 200), (300, 400)
        samples = [100, 200, 300, 400]
        data = struct.pack(f"<{len(samples)}h", *samples)
        frame = _frame(data, rate=16000, channels=2)

        result = provider.resample(frame, 16000, 1, 2, STREAM)
        assert result.channels == 1
        assert result.sample_rate == 16000
        out_samples = list(struct.unpack(f"<{len(result.data) // 2}h", result.data))
        assert out_samples == [150, 350]

    def test_mono_to_stereo(self):
        """Mono -> stereo duplicates samples."""
        provider = LinearResamplerProvider()
        samples = [100, 200]
        data = struct.pack(f"<{len(samples)}h", *samples)
        frame = _frame(data, rate=16000, channels=1)

        result = provider.resample(frame, 16000, 2, 2, STREAM)
        assert result.channels == 2
        out_samples = list(struct.unpack(f"<{len(result.data) // 2}h", result.data))
        assert out_samples == [100, 100, 200, 200]

    def test_downsample_48k_to_16k(self):
        """48kHz -> 16kHz reduces sample count by ~3x."""
        provider = LinearResamplerProvider()
        # 6 mono samples at 48kHz
        samples = [0, 100, 200, 300, 400, 500]
        data = struct.pack(f"<{len(samples)}h", *samples)
        frame = _frame(data, rate=48000, channels=1)

        result = provider.resample(frame, 16000, 1, 2, STREAM)
        assert result.sample_rate == 16000
        out_samples = list(struct.unpack(f"<{len(result.data) // 2}h", result.data))
        assert len(out_samples) == 2  # 6 * 16000/48000 = 2

    def test_upsample_16k_to_48k(self):
        """16kHz -> 48kHz increases sample count by 3x."""
        provider = LinearResamplerProvider()
        samples = [100, 200, 300]
        data = struct.pack(f"<{len(samples)}h", *samples)
        frame = _frame(data, rate=16000, channels=1)

        result = provider.resample(frame, 48000, 1, 2, STREAM)
        assert result.sample_rate == 48000
        out_samples = list(struct.unpack(f"<{len(result.data) // 2}h", result.data))
        assert len(out_samples) == 9  # 3 * 48000/16000 = 9

    def test_sample_width_conversion_2_to_4(self):
        """16-bit -> 32-bit scales sample values."""
        provider = LinearResamplerProvider()
        samples = [1000, -1000]
        data = struct.pack("<2h", *samples)
        frame = _frame(data, rate=16000, channels=1, width=2)

        result = provider.resample(frame, 16000, 1, 4, STREAM)
        assert result.sample_width == 4
        out_samples = list(struct.unpack(f"<{len(result.data) // 4}i", result.data))
        # Values should be scaled up proportionally
        assert len(out_samples) == 2
        assert out_samples[0] > 1000
        assert out_samples[1] < -1000

    def test_combined_conversion(self):
        """48kHz stereo -> 16kHz mono with format change."""
        provider = LinearResamplerProvider()
        # 6 stereo frames at 48kHz = 12 samples
        samples = [100, 100, 200, 200, 300, 300, 400, 400, 500, 500, 600, 600]
        data = struct.pack(f"<{len(samples)}h", *samples)
        frame = _frame(data, rate=48000, channels=2)

        result = provider.resample(frame, 16000, 1, 2, STREAM)
        assert result.sample_rate == 16000
        assert result.channels == 1
        assert result.sample_width == 2

    def test_preserves_timestamp(self):
        provider = LinearResamplerProvider()
        frame = AudioFrame(
            data=struct.pack("<2h", 100, 200),
            sample_rate=48000,
            channels=1,
            sample_width=2,
            timestamp_ms=42.0,
        )
        result = provider.resample(frame, 16000, 1, 2, STREAM)
        assert result.timestamp_ms == 42.0

    def test_preserves_metadata(self):
        provider = LinearResamplerProvider()
        frame = AudioFrame(
            data=struct.pack("<2h", 100, 200),
            sample_rate=48000,
            channels=1,
            sample_width=2,
            metadata={"key": "value"},
        )
        result = provider.resample(frame, 16000, 1, 2, STREAM)
        assert result.metadata["key"] == "value"

    def test_unsupported_width_rejected_by_audio_frame(self):
        """Unsupported sample width (3 bytes) is rejected by AudioFrame validation."""
        import pytest

        with pytest.raises(ValueError, match="sample_width must be 1, 2, or 4"):
            _frame(b"\x00\x00\x00", rate=16000, channels=1, width=3)

    def test_reset_and_close_are_noop(self):
        """reset() and close() don't raise."""
        provider = LinearResamplerProvider()
        provider.reset()
        provider.close()


# ---------------------------------------------------------------------------
# MockResamplerProvider
# ---------------------------------------------------------------------------


class TestMockResamplerProvider:
    def test_name(self):
        assert MockResamplerProvider().name == "mock"

    def test_passthrough(self):
        """Mock passes frames through unchanged."""
        mock = MockResamplerProvider()
        frame = _frame(b"\x01\x00")
        result = mock.resample(frame, 48000, 2, 4, STREAM)
        assert result is frame

    def test_records_calls(self):
        mock = MockResamplerProvider()
        frame = _frame()
        mock.resample(frame, 48000, 2, 4, STREAM)

        assert len(mock.calls) == 1
        assert mock.calls[0].target_rate == 48000
        assert mock.calls[0].target_channels == 2
        assert mock.calls[0].target_width == 4
        assert mock.calls[0].frame is frame

    def test_reset(self):
        mock = MockResamplerProvider()
        mock.reset()
        assert mock.reset_count == 1

    def test_close(self):
        mock = MockResamplerProvider()
        mock.close()
        assert mock.closed


# ---------------------------------------------------------------------------
# The default a contract builds (RFC 12.3.3, RK-12.3.3-007)
# ---------------------------------------------------------------------------

# The thresholds the maintainer decided on 2026-11-27 (RMK-2029) are the
# benchmark's, figures.THDN_DB and figures.ALIAS_DB. The cost, a figure of the
# real clock, is the benchmark's alone: ``python -m benchmarks.media resample``.


def _through_the_default(signal: np.ndarray, src: int, dst: int) -> np.ndarray:
    """*signal*, sent in 20 ms frames to a pipeline whose stages work at *dst*.

    What its VAD receives, settled as the benchmark measures it.
    """
    vad = MockVADProvider()
    contract = AudioPipelineContract(internal_format=AudioFormat(sample_rate=dst))
    pipeline = AudioPipeline(AudioPipelineConfig(contract=contract, vad=vad))
    session = VoiceSession(id="s1", room_id="r1", participant_id="p1", channel_id="c1")
    pcm = np.rint(signal).astype(np.int16)
    step = src // figures.FRAMES_PER_SECOND
    for start in range(0, len(pcm) - step + 1, step):
        frame = AudioFrame(data=pcm[start : start + step].tobytes(), sample_rate=src)
        pipeline.process_inbound(session, frame)
    assert {f.sample_rate for f in vad.frames} == {dst}
    return figures.settled(
        [np.frombuffer(f.data, dtype=np.int16).astype(np.float64) for f in vad.frames]
    )


def _tone(rate: int, hz: float) -> np.ndarray:
    t = np.arange(int(rate * figures.SECONDS)) / rate
    return figures.AMPLITUDE * np.sin(2 * np.pi * hz * t)


@pytest.mark.parametrize(("src", "dst"), figures.PAIRS)
def test_the_default_resampler_leaves_a_tone_clean(src: int, dst: int) -> None:
    out = _through_the_default(_tone(src, figures.TONE_HZ), src, dst)
    thdn_db = figures.thdn_db(out, dst, figures.TONE_HZ)
    assert thdn_db <= figures.THDN_DB


@pytest.mark.parametrize(("src", "dst"), [p for p in figures.PAIRS if p[1] < p[0]])
def test_the_default_resampler_removes_what_the_target_rate_cannot_carry(
    src: int, dst: int
) -> None:
    high = _tone(src, figures.alias_tone_hz(src, dst))
    alias_db = figures.level_db(_through_the_default(high, src, dst), high)
    assert alias_db <= figures.ALIAS_DB


class _ReplyTTS(TTSProvider):
    """Each reply a 20 ms chunk at 16 kHz: a loud tone, or silence."""

    async def synthesize(self, text: str, *, voice: str | None = None) -> object:
        raise NotImplementedError

    async def synthesize_stream(
        self, text: str, *, voice: str | None = None
    ) -> AsyncIterator[AudioChunk]:
        pcm = _tone(16000, 440.0)[:320] * (text == "loud")
        yield AudioChunk(data=np.rint(pcm).astype(np.int16).tobytes(), sample_rate=16000)


# The resampler a pipeline's outbound path converts with: the default it
# builds, or one the integrator configured, which serves both directions.
_OUTBOUND_RESAMPLERS = [
    pytest.param(None, id="the default"),
    pytest.param(SincResamplerProvider, id="a configured sinc"),
]


async def _speaking_room(
    resampler: type[ResamplerProvider] | ResamplerProvider | None = None,
    tts: TTSProvider | None = None,
) -> tuple[RoomKit, VoiceChannel, MockVoiceBackend, VoiceSession]:
    """A voice session whose replies go out at 8 kHz, from TTS at 16 kHz.

    Its backend has no INTERRUPTION: a cut leaves the cut reply streaming.
    """
    backend = MockVoiceBackend()
    contract = AudioPipelineContract(transport_outbound_format=AudioFormat(sample_rate=8000))
    channel = VoiceChannel(
        "voice-1",
        tts=tts or _ReplyTTS(),
        backend=backend,
        pipeline=AudioPipelineConfig(
            contract=contract, resampler=resampler() if isinstance(resampler, type) else resampler
        ),
    )
    kit = RoomKit(voice=backend)
    kit.register_channel(channel)
    await kit.create_room(room_id="r1")
    await kit.attach_channel("r1", "voice-1")
    session = await kit.connect_voice("r1", "user-1", "voice-1")
    return kit, channel, backend, session


@pytest.mark.parametrize("resampler", _OUTBOUND_RESAMPLERS)
async def test_a_reply_does_not_open_with_the_end_of_the_one_before(
    resampler: type[ResamplerProvider] | None,
) -> None:
    """The sinc keeps a stream's last samples for its next frame; a reply is a new stream."""
    kit, channel, backend, session = await _speaking_room(resampler)

    await channel.say(session, "loud")
    await channel.say(session, "quiet")

    loud, quiet = (np.frombuffer(audio, dtype=np.int16) for _, audio in backend.sent_audio)
    assert np.abs(loud).max() > 10000
    opening = int(np.abs(quiet).max())  # the loud reply's end, carried over
    assert opening == 0
    await kit.close()


@pytest.mark.parametrize("resampler", _OUTBOUND_RESAMPLERS)
async def test_a_reply_cut_short_leaves_nothing_for_the_next(
    resampler: type[ResamplerProvider] | None,
) -> None:
    """A barge-in closes the reply's stream mid-way: its kept samples go with it."""
    kit, channel, backend, session = await _speaking_room(resampler)

    async def loud() -> AsyncIterator[AudioChunk]:
        for _ in range(5):
            async for chunk in _ReplyTTS().synthesize_stream("loud"):
                yield chunk

    reply = channel._wrap_outbound(session, loud())  # noqa: SLF001 - the TTS path's own wrapper
    await anext(reply)
    await reply.aclose()  # the transport stops reading: a cut
    await channel.say(session, "quiet")

    [(_, quiet)] = backend.sent_audio
    opening = int(np.abs(np.frombuffer(quiet, dtype=np.int16)).max())
    assert opening == 0
    await kit.close()


# Two replies told apart by their length: a tone, and how many 20 ms chunks.
_REPLIES = {"low": (440.0, 6), "high": (1000.0, 10)}


def _reply_chunks(text: str) -> list[AudioChunk]:
    hz, chunks = _REPLIES[text]
    pcm = np.rint(figures.AMPLITUDE * np.sin(2 * np.pi * hz * np.arange(320 * chunks) / 16000))
    data = pcm.astype(np.int16).tobytes()
    step = 640  # 20 ms at 16 kHz
    return [
        AudioChunk(data=data[i : i + step], sample_rate=16000) for i in range(0, len(data), step)
    ]


class _ToneTTS(TTSProvider):
    """Each reply of ``_REPLIES``, chunk by chunk."""

    async def synthesize(self, text: str, *, voice: str | None = None) -> object:
        raise NotImplementedError

    async def synthesize_stream(
        self, text: str, *, voice: str | None = None
    ) -> AsyncIterator[AudioChunk]:
        for chunk in _reply_chunks(text):
            yield chunk


class _TakingTurnsTTS(_ToneTTS):
    """Two replies whose chunks alternate once the second one streams.

    The first sends two chunks alone, then waits for the second; from there
    each hands the other the next chunk, until one of them has ended.
    """

    def __init__(self) -> None:
        self.waiting = asyncio.Event()
        self._turn = asyncio.Condition()
        self._replies = 0
        self._next = 0
        self._ended: set[int] = set()

    def _may_go(self, me: int) -> bool:
        return self._replies == 2 and (self._next == me or 1 - me in self._ended)

    async def synthesize_stream(
        self, text: str, *, voice: str | None = None
    ) -> AsyncIterator[AudioChunk]:
        async with self._turn:
            me, self._replies = self._replies, self._replies + 1
            self._turn.notify_all()
        for index, chunk in enumerate(_reply_chunks(text)):
            if me == 1 or index >= 2:
                self.waiting.set()
                async with self._turn:
                    await self._turn.wait_for(lambda: self._may_go(me))
            yield chunk
            async with self._turn:
                self._next = 1 - me
                self._turn.notify_all()
        async with self._turn:
            self._ended.add(me)
            self._turn.notify_all()


async def _alone(text: str, resampler: type[ResamplerProvider] | None) -> np.ndarray:
    """What the session receives of reply *text*, nothing else playing."""
    kit, channel, backend, session = await _speaking_room(resampler, _ToneTTS())
    await channel.say(session, text)
    await kit.close()
    [(_, audio)] = backend.sent_audio
    return np.frombuffer(audio, dtype=np.int16).astype(np.int64)


@pytest.mark.parametrize("resampler", _OUTBOUND_RESAMPLERS)
async def test_two_replies_at_once_on_a_session_each_sound_as_alone(
    resampler: type[ResamplerProvider] | None,
) -> None:
    """A say() cuts the reply under way, which a backend without INTERRUPTION
    goes on playing: both stream to the session at once, the cut one ending
    first, and each keeps its own resampler stream (RMK-2285)."""
    tts = _TakingTurnsTTS()
    kit, channel, backend, session = await _speaking_room(resampler, tts)

    first = asyncio.create_task(channel.say(session, "low"))
    await asyncio.wait_for(tts.waiting.wait(), 1)
    await channel.say(session, "high")
    await first
    await kit.close()

    sent = {len(audio) // 2: audio for _, audio in backend.sent_audio}
    worst = {}
    for text in _REPLIES:
        alone = await _alone(text, resampler)
        heard = np.frombuffer(sent[len(alone)], dtype=np.int16).astype(np.int64)
        worst[text] = int(np.abs(heard - alone).max())
    assert max(worst.values()) <= 1, worst


class _HeldStreams(SincResamplerProvider):
    """The sinc, telling which streams it holds history for: converted, not reset since."""

    def __init__(self) -> None:
        super().__init__()
        self.held: set[str] = set()

    def resample(
        self,
        frame: AudioFrame,
        target_rate: int,
        target_channels: int,
        target_width: int,
        stream: str,
    ) -> AudioFrame:
        if frame.sample_rate != target_rate:
            self.held.add(stream)
        return super().resample(frame, target_rate, target_channels, target_width, stream)

    def reset(self, stream: str | None = None) -> None:
        if stream is None:
            self.held.clear()
        else:
            self.held.discard(stream)
        super().reset(stream)


async def test_a_reply_s_stream_is_released_when_it_ends_or_is_cut() -> None:
    """Each reply is a stream of its own: once it has ended, or been cut,
    nothing of it is left in the resampler (RMK-2285)."""
    tts, resampler = _TakingTurnsTTS(), _HeldStreams()
    kit, channel, backend, session = await _speaking_room(resampler, tts)

    first = asyncio.create_task(channel.say(session, "low"))
    await asyncio.wait_for(tts.waiting.wait(), 1)
    await channel.say(session, "high")  # cuts "low", which plays on
    await first

    assert len(backend.sent_audio) == 2
    assert resampler.held == set()
    await kit.close()


def test_a_session_s_outbound_streams_are_released_when_it_ends() -> None:
    """What ``process_outbound()`` converted for a session, which no reply's
    end releases, goes when the session ends (RFC §12.3.1, RMK-2285)."""
    resampler = _HeldStreams()
    contract = AudioPipelineContract(transport_outbound_format=AudioFormat(sample_rate=8000))
    pipeline = AudioPipeline(AudioPipelineConfig(contract=contract, resampler=resampler))
    session = VoiceSession(id="s1", room_id="r1", participant_id="p1", channel_id="c1")
    pipeline.on_session_active(session)
    for chunk in _reply_chunks("low"):
        pipeline.process_outbound(session, AudioFrame(data=chunk.data, sample_rate=16000))
    assert resampler.held

    pipeline.on_session_ended(session)

    assert resampler.held == set()


class _ReplyOverTheBridge(_ToneTTS):
    """A reply that lets one of Alice's frames through the bridge before each chunk."""

    def __init__(self) -> None:
        self.bridge_frame: Callable[[int], Awaitable[None]] | None = None

    async def synthesize_stream(
        self, text: str, *, voice: str | None = None
    ) -> AsyncIterator[AudioChunk]:
        for index, chunk in enumerate(_reply_chunks(text)):
            if self.bridge_frame is not None:
                await self.bridge_frame(index)
            yield chunk


async def _bridged_room(
    tts: TTSProvider, resampler: ResamplerProvider | None = None
) -> tuple[RoomKit, VoiceChannel, MockVoiceBackend, VoiceSession, VoiceSession]:
    """Alice and Bob bridged at 16 kHz, Bob's transport at 8 kHz: his pipeline
    converts what the bridge forwards to him, and his replies."""
    backend = MockVoiceBackend()
    contract = AudioPipelineContract(transport_outbound_format=AudioFormat(sample_rate=8000))
    channel = VoiceChannel(
        "voice-1",
        tts=tts,
        backend=backend,
        bridge=True,
        pipeline=AudioPipelineConfig(contract=contract, resampler=resampler),
    )
    kit = RoomKit(voice=backend)
    kit.register_channel(channel)
    await kit.create_room(room_id="r1")
    await kit.attach_channel("r1", "voice-1")
    alice = await kit.connect_voice("r1", "alice", "voice-1")
    bob = await kit.connect_voice("r1", "bob", "voice-1")
    return kit, channel, backend, alice, bob


def _heard(backend: MockVoiceBackend, session: VoiceSession) -> list[np.ndarray]:
    return [
        np.frombuffer(audio, dtype=np.int16).astype(np.int64)
        for sid, audio in backend.sent_audio
        if sid == session.id
    ]


async def test_bridged_audio_and_a_reply_to_one_session_each_sound_as_alone() -> None:
    """Bob hears Alice through the bridge while a reply plays to him: each
    keeps its own stream in his outbound resampler (RMK-2285)."""
    alice_frames = [AudioFrame(data=c.data, sample_rate=16000) for c in _reply_chunks("low")]

    async def bridged_alone() -> np.ndarray:
        kit, _, backend, alice, bob = await _bridged_room(_ToneTTS())
        for frame in alice_frames:
            await backend.simulate_audio_received(alice, frame)
        await kit.close()
        return np.concatenate(_heard(backend, bob))

    tts = _ReplyOverTheBridge()
    kit, channel, backend, alice, bob = await _bridged_room(tts)

    async def bridge_frame(index: int) -> None:
        if index < len(alice_frames):
            await backend.simulate_audio_received(alice, alice_frames[index])

    tts.bridge_frame = bridge_frame
    await channel.say(bob, "high")
    await kit.close()

    *bridged, reply = _heard(backend, bob)
    worst = {
        "bridged": int(np.abs(np.concatenate(bridged) - await bridged_alone()).max()),
        "reply": int(np.abs(reply - await _alone("high", None)).max()),
    }
    assert max(worst.values()) <= 1, worst


async def test_the_bridge_s_stream_to_a_session_is_released_when_the_other_party_leaves() -> None:
    """Once Alice leaves, nothing feeds Bob through the bridge: what his
    resampler kept of her goes, and the next party does not open with it."""
    resampler = _HeldStreams()
    kit, _, backend, alice, bob = await _bridged_room(_ToneTTS(), resampler)
    for chunk in _reply_chunks("low"):
        frame = AudioFrame(data=chunk.data, sample_rate=16000)
        await backend.simulate_audio_received(alice, frame)
    assert resampler.held  # Bob's stream from the bridge

    await kit.disconnect_voice(alice)

    assert resampler.held == set()
    await kit.close()


@pytest.mark.parametrize("width", [1, 4])
def test_voice_channel_rejects_non_pcm16_transport_output(width: int) -> None:
    contract = AudioPipelineContract(transport_outbound_format=AudioFormat(sample_width=width))
    with pytest.raises(ValueError, match=rf"16-bit PCM.*sample_width={width}"):
        VoiceChannel("voice", pipeline=AudioPipelineConfig(contract=contract))


def test_voice_channel_accepts_pcm16_transport_output() -> None:
    contract = AudioPipelineContract(
        internal_format=AudioFormat(sample_width=4),
        transport_outbound_format=AudioFormat(sample_width=2),
    )
    VoiceChannel("voice", pipeline=AudioPipelineConfig(contract=contract))


@pytest.mark.parametrize("width", [1, 2, 4])
def test_standalone_pipeline_converts_all_transport_output_widths(width: int) -> None:
    contract = AudioPipelineContract(transport_outbound_format=AudioFormat(sample_width=width))
    pipeline = AudioPipeline(AudioPipelineConfig(contract=contract))
    session = VoiceSession(id="s", room_id="r", participant_id="p", channel_id="voice")
    out = pipeline.process_outbound(session, _frame(struct.pack("<4h", 32767, 0, 32767, 0)))
    maximum = (1 << (width * 8 - 1)) - 1
    assert out.sample_width == width
    assert out.data == (maximum.to_bytes(width, "little") + bytes(width)) * 2
