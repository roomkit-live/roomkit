"""Tests for windowed sinc interpolation resampler provider."""

from __future__ import annotations

import logging
import math
import struct
import sys
from unittest.mock import patch

import numpy as np
import pytest
from benchmarks.media import resample as figures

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
    provider: SincResamplerProvider,
    pcm: np.ndarray,
    src: int,
    dst: int,
    frame: int,
    channels: tuple[int, int] = (1, 1),
) -> list[np.ndarray]:
    """Interleaved *pcm* sent in frames of *frame* samples a channel, from
    ``channels[0]`` channels to ``channels[1]``; what each call gives, then the flush."""
    out = []
    step = frame * channels[0]
    for i in range(0, len(pcm), step):
        sent = _frame(pcm[i : i + step].tobytes(), rate=src, channels=channels[0])
        result = provider.resample(sent, dst, channels[1], 2, STREAM)
        out.append(np.frombuffer(result.data, dtype=np.int16))
    flushed = provider.flush(dst, channels[1], 2, STREAM)
    assert flushed is not None
    return [*out, np.frombuffer(flushed.data, dtype=np.int16)]


def _settled_level(provider: SincResamplerProvider, hz: float, src: int, dst: int) -> np.ndarray:
    """A tone of *hz* sent in 20 ms frames: the settled output, as the benchmark reads it."""
    frames = _convert(provider, _tone(src, src, hz), src, dst, src // 50)[:-1]
    return figures.settled([f.astype(np.float64) for f in frames])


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
            (11025, 16000, 441),  # a bank too large: each output's taps gathered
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
        ("src", "dst", "channels"),
        [
            (8000, 16000, (1, 1)),
            (16000, 8000, (1, 1)),
            (24000, 16000, (1, 1)),
            (44100, 16000, (1, 1)),
            (16000, 11025, (1, 1)),  # NumPy gathers each output's taps
            (24000, 16000, (2, 1)),
            (24000, 16000, (2, 2)),
            (16000, 48000, (1, 2)),
        ],
    )
    def test_without_numpy_the_same_kernel_gives_the_same_samples(self, src, dst, channels):
        frame = src // 50
        pcm = _tone(src, frame * 3 * channels[0], hz=1000.0)
        if channels[0] == 2:
            pcm[1::2] = _tone(src, frame * 3, hz=300.0)  # the right channel differs
        with_numpy = _convert(SincResamplerProvider(), pcm, src, dst, frame, channels)
        pure = _convert(_pure_python(), pcm, src, dst, frame, channels)
        diff = np.concatenate(with_numpy).astype(np.int32) - np.concatenate(pure)
        assert np.abs(diff).max() <= 1

    @pytest.mark.parametrize(
        ("src", "dst"),
        [(16000, 8000), (24000, 16000), (48000, 16000), (44100, 16000), (16000, 11025)],
    )
    def test_what_lies_just_past_the_target_nyquist_frequency_is_removed(self, src, dst):
        """At 0.53 of the target rate the kernel gives about -65 dB; a broken window
        or cutoff lets it through (-31 dB without the window, 0 dB at a cutoff past it)."""
        hz = 0.53 * dst
        reference = _tone(src, src, hz).astype(np.float64)
        alias_db = figures.level_db(
            _settled_level(SincResamplerProvider(), hz, src, dst), reference
        )
        assert alias_db <= -55.0

    @pytest.mark.parametrize(("src", "dst"), [(8000, 16000), (16000, 48000), (11025, 16000)])
    def test_an_upsampling_leaves_no_image_just_past_the_source_band(self, src, dst):
        """A tone at 0.47 of the source rate: its image above the source's Nyquist
        frequency about -46 dB against what comes out (-10 dB without the window)."""
        out = _settled_level(SincResamplerProvider(), 0.47 * src, src, dst)
        assert figures.image_db(out, dst, src / 2) <= -40.0

    @pytest.mark.parametrize(
        ("src", "dst", "frame"),
        [(8000, 16000, 160), (48000, 16000, 1000), (16000, 48000, 320), (44100, 16000, 256)],
    )
    def test_the_stream_and_its_flush_give_every_input_after_the_delay(self, src, dst, frame):
        """An impulse on the first input marks the delay; after it, the input's whole
        duration at the target rate, its last sample's kernel included."""
        pcm = _tone(src, frame * 10)
        pcm[: 2 * frame] = 0
        pcm[0] = 30000
        out = np.concatenate(_convert(SincResamplerProvider(), pcm, src, dst, frame))
        reach = dst * 3 // 1000  # the kernel's reach is under 3 ms, never a frame
        delay = int(np.argmax(np.abs(out[:reach].astype(np.int32))))
        assert delay > 0
        assert len(out) == delay + -(-len(pcm) * dst // src)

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

    @pytest.mark.parametrize("make", [SincResamplerProvider, _pure_python])
    def test_sample_width_conversion_2_to_4(self, make):
        """16-bit -> 32-bit scales by full scale, and clips the one value past it."""
        data = struct.pack("<4h", 1000, -1000, 32767, -32768)
        frame = _frame(data, rate=16000, channels=1, width=2)

        result = make().resample(frame, 16000, 1, 4, STREAM)
        assert result.sample_width == 4
        assert _decode(result.data, width=4) == [65538000, -65538000, 2147483647, -2147483648]

    def test_a_full_scale_square_saturates_without_wrapping(self):
        """The kernel overshoots a square's edges: clipped to the width, never wrapped.

        Python's path clamps integers, so the NumPy path agreeing with it
        shows its float samples are clipped before they are cast.
        """
        square = np.where(np.sin(2 * np.pi * 1000 * np.arange(2880) / 48000) >= 0, 32767, -32768)
        pcm = square.astype(np.int16)
        with_numpy = np.concatenate(_convert(SincResamplerProvider(), pcm, 48000, 16000, 960))
        pure = np.concatenate(_convert(_pure_python(), pcm, 48000, 16000, 960))
        assert (with_numpy.max(), with_numpy.min()) == (32767, -32768)
        assert np.abs(with_numpy.astype(np.int32) - pure).max() <= 1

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


@pytest.mark.parametrize("make", [SincResamplerProvider, _pure_python])
@pytest.mark.parametrize(("first_width", "last_width"), [(2, 4), (4, 2)])
def test_changing_width_preserves_filter_history_amplitude(make, first_width, last_width):
    loud = _frame(struct.pack("<h", 8000) * 320)
    silent = _frame(bytes(640))

    def convert(width):
        resampler = make()
        resampler.resample(loud, 8000, 1, width, STREAM)
        tail = resampler.flush(8000, 1, last_width, STREAM)
        assert tail is not None
        resampler.resample(loud, 8000, 1, width, STREAM)
        next_frame = resampler.resample(silent, 8000, 1, last_width, STREAM)
        return tail.data, next_frame.data

    assert convert(first_width) == convert(last_width)
