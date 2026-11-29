"""Tests for pluggable resampler providers."""

from __future__ import annotations

import struct
from collections.abc import AsyncIterator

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


async def _speaking_room() -> tuple[RoomKit, VoiceChannel, MockVoiceBackend, VoiceSession]:
    """A voice session whose replies go out at 8 kHz, from TTS at 16 kHz."""
    backend = MockVoiceBackend()
    contract = AudioPipelineContract(transport_outbound_format=AudioFormat(sample_rate=8000))
    channel = VoiceChannel(
        "voice-1",
        tts=_ReplyTTS(),
        backend=backend,
        pipeline=AudioPipelineConfig(contract=contract),
    )
    kit = RoomKit(voice=backend)
    kit.register_channel(channel)
    await kit.create_room(room_id="r1")
    await kit.attach_channel("r1", "voice-1")
    session = await kit.connect_voice("r1", "user-1", "voice-1")
    return kit, channel, backend, session


async def test_a_reply_does_not_open_with_the_end_of_the_one_before() -> None:
    """The default keeps a stream's last samples for its next frame; a reply is a new stream."""
    kit, channel, backend, session = await _speaking_room()

    await channel.say(session, "loud")
    await channel.say(session, "quiet")

    loud, quiet = (np.frombuffer(audio, dtype=np.int16) for _, audio in backend.sent_audio)
    assert np.abs(loud).max() > 10000
    opening = int(np.abs(quiet).max())  # the loud reply's end, carried over
    assert opening == 0
    await kit.close()


async def test_a_reply_cut_short_leaves_nothing_for_the_next() -> None:
    """A barge-in closes the reply's stream mid-way: its kept samples go with it."""
    kit, channel, backend, session = await _speaking_room()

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
