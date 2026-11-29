"""Tests for windowed sinc interpolation resampler provider."""

from __future__ import annotations

import logging
import math
import struct
import sys
from unittest.mock import patch

import numpy as np
import pytest

from roomkit.voice.audio_frame import AudioFrame
from roomkit.voice.pipeline.resampler.sinc import SincResamplerProvider

# These exercise one stream's history; isolation between streams is the
# subject of tests/voice/pipeline/test_stream_conformance.py.
STREAM = "s1"


def _frame(
    data: bytes = b"\x00\x00",
    rate: int = 16000,
    channels: int = 1,
    width: int = 2,
) -> AudioFrame:
    return AudioFrame(data=data, sample_rate=rate, channels=channels, sample_width=width)


def _decode(data: bytes, width: int = 2) -> list[int]:
    fmt = {1: "b", 2: "h", 4: "i"}[width]
    n = len(data) // width
    return list(struct.unpack(f"<{n}{fmt}", data))


def _tone(rate: int, n: int, hz: float = 400.0, amplitude: float = 10000.0) -> np.ndarray:
    return np.rint(amplitude * np.sin(2 * np.pi * hz * np.arange(n) / rate)).astype(np.int16)


def _convert(
    provider: SincResamplerProvider, pcm: np.ndarray, src: int, dst: int, frame: int
) -> list[np.ndarray]:
    """*pcm* sent in frames of *frame* samples; what each call gives, then the flush."""
    out = []
    for i in range(0, len(pcm), frame):
        sent = _frame(pcm[i : i + frame].tobytes(), rate=src)
        out.append(np.frombuffer(provider.resample(sent, dst, 1, 2, STREAM).data, dtype=np.int16))
    flushed = provider.flush(dst, 1, 2, STREAM)
    assert flushed is not None
    return [*out, np.frombuffer(flushed.data, dtype=np.int16)]


def _pure_python(taps: int = 16) -> SincResamplerProvider:
    """The provider as a process without NumPy builds it."""
    with patch.dict(sys.modules, {"numpy": None}):
        return SincResamplerProvider(taps=taps)


class TestSincResamplerProvider:
    def test_name(self):
        assert SincResamplerProvider().name == "sinc"

    def test_noop_when_format_matches(self):
        """Returns the exact same frame object when no conversion is needed."""
        provider = SincResamplerProvider()
        frame = _frame(b"\x01\x00\x02\x00")
        result = provider.resample(frame, 16000, 1, 2, STREAM)
        assert result is frame

    @pytest.mark.parametrize("taps", [16, 8])
    @pytest.mark.parametrize(
        ("src", "dst"),
        [(8000, 16000), (16000, 8000), (48000, 16000), (16000, 48000), (44100, 16000)],
    )
    def test_each_frame_gives_its_duration_at_the_target_rate(self, src, dst, taps):
        """From the first frame on: the stream is delayed by the kernel, not by a frame."""
        provider = SincResamplerProvider(taps=taps)
        n = src // 50  # 20 ms
        frame = _frame(_tone(src, n).tobytes(), rate=src)
        for _ in range(3):
            result = provider.resample(frame, dst, 1, 2, STREAM)
            assert (result.sample_rate, result.channels, result.sample_width) == (dst, 1, 2)
            assert len(_decode(result.data)) == n * dst // src

    @pytest.mark.parametrize(
        ("src", "dst", "frame"),
        [
            (8000, 16000, 160),
            (48000, 16000, 960),
            (48000, 16000, 1000),  # a third of a sample left over at each frame
            (16000, 48000, 112),
            (44100, 16000, 441),
            (44100, 16000, 256),  # frames that end mid-cycle
        ],
    )
    def test_a_tone_cut_into_frames_comes_out_as_the_tone_converted_whole(self, src, dst, frame):
        """No click and no phase jump at a frame's edge, and no drift in length."""
        pcm = _tone(src, frame * (src // frame // 5))  # about 200 ms
        framed = _convert(SincResamplerProvider(), pcm, src, dst, frame)
        whole = _convert(SincResamplerProvider(), pcm, src, dst, len(pcm))

        assert sum(len(f) for f in framed[:-1]) == len(pcm) * dst // src
        diff = np.abs(np.concatenate(framed).astype(np.int32) - np.concatenate(whole))
        assert diff.max() <= 1, f"framed and whole differ by {diff.max()}"

    @pytest.mark.parametrize(
        ("src", "dst"), [(8000, 16000), (16000, 8000), (24000, 16000), (44100, 16000)]
    )
    def test_without_numpy_the_same_kernel_gives_the_same_samples(self, src, dst):
        pcm = _tone(src, src // 50 * 3, hz=1000.0)
        with_numpy = np.concatenate(_convert(SincResamplerProvider(), pcm, src, dst, src // 50))
        pure = np.concatenate(_convert(_pure_python(), pcm, src, dst, src // 50))
        assert np.abs(with_numpy.astype(np.int32) - pure).max() <= 1

    def test_channel_conversion_stereo_to_mono(self):
        """Stereo -> mono averages L+R channels."""
        provider = SincResamplerProvider()
        # 2 stereo frames: (100, 200), (300, 400)
        samples = [100, 200, 300, 400]
        data = struct.pack(f"<{len(samples)}h", *samples)
        frame = _frame(data, rate=16000, channels=2)

        result = provider.resample(frame, 16000, 1, 2, STREAM)
        assert result.channels == 1
        out = _decode(result.data)
        assert out == [150, 350]

    def test_channel_and_rate_conversion_combined(self):
        """48kHz stereo -> 16kHz mono."""
        provider = SincResamplerProvider()
        # 6 stereo frames at 48kHz = 12 samples
        samples = [100, 100, 200, 200, 300, 300, 400, 400, 500, 500, 600, 600]
        data = struct.pack(f"<{len(samples)}h", *samples)
        frame = _frame(data, rate=48000, channels=2)

        result = provider.resample(frame, 16000, 1, 2, STREAM)
        assert result.sample_rate == 16000
        assert result.channels == 1
        assert result.sample_width == 2

    def test_sample_width_conversion_2_to_4(self):
        """16-bit -> 32-bit scales sample values."""
        provider = SincResamplerProvider()
        samples = [1000, -1000]
        data = struct.pack("<2h", *samples)
        frame = _frame(data, rate=16000, channels=1, width=2)

        result = provider.resample(frame, 16000, 1, 4, STREAM)
        assert result.sample_width == 4
        out = _decode(result.data, width=4)
        assert len(out) == 2
        assert out[0] > 1000
        assert out[1] < -1000

    def test_preserves_timestamp(self):
        provider = SincResamplerProvider()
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
        provider = SincResamplerProvider()
        frame = AudioFrame(
            data=struct.pack("<2h", 100, 200),
            sample_rate=48000,
            channels=1,
            sample_width=2,
            metadata={"key": "value"},
        )
        result = provider.resample(frame, 16000, 1, 2, STREAM)
        assert result.metadata["key"] == "value"

    def test_reset_and_close_clear_state(self):
        """reset() and close() clear state and don't raise."""
        provider = SincResamplerProvider()
        # Build up some state
        n = 160
        samples = [int(1000 * math.sin(2 * math.pi * 400 * i / 8000)) for i in range(n)]
        data = struct.pack(f"<{n}h", *samples)
        frame = _frame(data, rate=8000)
        provider.resample(frame, 16000, 1, 2, STREAM)
        assert len(provider._state) > 0

        provider.reset()
        assert len(provider._state) == 0

        provider.resample(frame, 16000, 1, 2, STREAM)
        provider.close()
        assert len(provider._state) == 0

    @pytest.mark.parametrize(("src", "dst"), [(8000, 16000), (48000, 16000), (44100, 16000)])
    def test_a_constant_level_comes_out_unchanged_once_the_kernel_is_filled(self, src, dst):
        provider = SincResamplerProvider()
        frame = _frame(struct.pack(f"<{src // 50}h", *[500] * (src // 50)), rate=src)
        provider.resample(frame, dst, 1, 2, STREAM)  # the kernel fills from silence
        for _ in range(2):
            assert set(_decode(provider.resample(frame, dst, 1, 2, STREAM).data)) == {500}

    def test_flush_gives_the_end_the_last_frame_still_owed(self):
        """The few samples whose kernel reached past the last input, with silence after it."""
        provider = SincResamplerProvider()
        for i in range(3):
            pcm = _tone(8000, 480)[i * 160 : (i + 1) * 160]
            provider.resample(_frame(pcm.tobytes(), rate=8000), 16000, 1, 2, STREAM)

        flushed = provider.flush(16000, 1, 2, STREAM)

        assert flushed is not None
        assert (flushed.sample_rate, flushed.channels, flushed.sample_width) == (16000, 1, 2)
        out = _decode(flushed.data)
        assert 0 < len(out) <= 48  # 3 ms at 16 kHz: the kernel's reach, not a frame
        assert 5000 < max(abs(s) for s in out) <= 11000  # the tone's end, no garbage

    def test_flush_clears_state(self):
        """State is empty after flush."""
        provider = SincResamplerProvider()
        n = 160
        samples = [int(1000 * math.sin(2 * math.pi * 400 * i / 8000)) for i in range(n)]
        data = struct.pack(f"<{n}h", *samples)
        frame = _frame(data, rate=8000)

        provider.resample(frame, 16000, 1, 2, STREAM)
        assert len(provider._state) > 0

        provider.flush(16000, 1, 2, STREAM)
        assert len(provider._state) == 0

    def test_flush_no_pending_returns_none(self):
        """flush() returns None when no pending frame exists."""
        provider = SincResamplerProvider()
        assert provider.flush(16000, 1, 2, STREAM) is None

    def test_rates_too_far_apart_for_a_kernel_are_converted_linearly(self, caplog):
        provider = SincResamplerProvider()
        frame = _frame(_tone(192000, 3840).tobytes(), rate=192000)  # 20 ms
        with caplog.at_level(logging.WARNING, logger="roomkit.voice.pipeline.resampler"):
            results = [provider.resample(frame, 1000, 1, 2, STREAM) for _ in range(2)]

        assert [len(_decode(r.data)) for r in results] == [20, 20]
        assert [r.message for r in caplog.records].count(
            "No sinc kernel fits 192000 Hz to 1000 Hz: converting it by linear interpolation"
        ) == 1

    def test_taps_below_one_are_refused(self):
        with pytest.raises(ValueError, match="taps must be at least 1"):
            SincResamplerProvider(taps=0)
