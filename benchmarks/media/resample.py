"""The artifacts the core's default resampler leaves (RFC §12.3.3, RK-12.3.3-007).

The RFC says implementations SHOULD resample with high quality, to avoid
artifacts that degrade VAD and STT accuracy, and gives no figure. The
maintainer decided the core's thresholds on 2026-11-27 (RMK-2029). The core's
default is the windowed sinc, ``SincResamplerProvider`` (NumPy is in every
voice extra), and the pure-Python ``LinearResamplerProvider`` without NumPy.
Both are measured, with the sinc's pure-Python path, whose cost decides the
default without NumPy, and ``NumpyResamplerProvider``, the default before;
frame by frame as the pipeline calls them (20 ms frames, one stream), on fixed
tones:

- ``thdn_db``: total harmonic distortion plus noise of a 1 kHz tone at -6 dBFS,
  the output's residual after a least-squares fit of the tone, against the tone;
- ``alias_db``: downsampling only, a tone a third of the way from the target's
  Nyquist frequency to the source's, which an ideal resampler removes: the
  output's level against the input's;
- ``image_db``: upsampling only, the output's energy above the source's Nyquist
  frequency against all of it, for the 1 kHz tone;
- ``us_per_frame``: the time one frame's conversion takes.

The figures are of the settled output (``settled``). A vendor's resampler is
its provider's to measure.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from unittest.mock import patch

import numpy as np

from roomkit.voice import AudioFrame
from roomkit.voice.pipeline.resampler import (
    LinearResamplerProvider,
    NumpyResamplerProvider,
    ResamplerProvider,
    SincResamplerProvider,
)

# The pipeline's usual pairs, then those the bridge, a conference's mix and a
# realtime session meet as well (RMK-2283): telephony and WebRTC both ways,
# and a speech-to-speech provider's 24 kHz.
PAIRS = (
    (8000, 16000),
    (16000, 8000),
    (24000, 16000),
    (48000, 16000),
    (16000, 48000),
    (44100, 16000),
    (48000, 8000),
    (8000, 48000),
    (16000, 24000),
    (8000, 24000),
    (48000, 24000),
    (24000, 8000),
    (24000, 48000),
)
TONE_HZ = 1000.0
AMPLITUDE = 16384.0  # -6 dBFS
SECONDS = 1.0
FRAMES_PER_SECOND = 50
# The frames a resampler's kernel fills in before its output is a steady tone.
SETTLE_FRAMES = 1
# The default's thresholds, decided by the maintainer on 2026-11-27: every
# pair's THD+N and alias at most these, and its median cost per frame, on one
# core.
DEFAULT = "sinc"
THDN_DB = -50.0
ALIAS_DB = -40.0
US_PER_FRAME = 50.0


def _pure_python_sinc() -> ResamplerProvider:
    """The sinc as a process without NumPy builds it: its pure-Python path."""
    with patch.dict(sys.modules, {"numpy": None}):
        return SincResamplerProvider()


def _providers() -> dict[str, ResamplerProvider]:
    return {
        DEFAULT: SincResamplerProvider(),
        "sinc-python": _pure_python_sinc(),
        "numpy": NumpyResamplerProvider(),
        "linear": LinearResamplerProvider(),
    }


def _tone(rate: int, hz: float) -> np.ndarray:
    t = np.arange(int(rate * SECONDS)) / rate
    return AMPLITUDE * np.sin(2 * np.pi * hz * t)


def _resample(
    provider: ResamplerProvider, signal: np.ndarray, src: int, dst: int
) -> tuple[np.ndarray, list[float]]:
    """*signal* converted frame by frame, settled, and the microseconds each frame took."""
    pcm = np.rint(signal).astype(np.int16)
    step = src // FRAMES_PER_SECOND
    out: list[np.ndarray] = []
    costs: list[float] = []
    for start in range(0, len(pcm) - step + 1, step):
        frame = AudioFrame(data=pcm[start : start + step].tobytes(), sample_rate=src, channels=1)
        began = time.perf_counter_ns()
        converted = provider.resample(frame, dst, 1, 2, "s")
        costs.append((time.perf_counter_ns() - began) / 1000)
        out.append(np.frombuffer(converted.data, dtype=np.int16).astype(np.float64))
    return settled(out), costs


def settled(frames: list[np.ndarray]) -> np.ndarray:
    """The output after its first frames: what a figure measures.

    A resampler with a kernel delays its output by half the kernel's length,
    a millisecond or two: over that first stretch the tone's onset ramps in,
    which no steady tone fits. THD+N and alias are figures of the steady
    state, so the first frame is left out, for every resampler alike.
    """
    return np.concatenate(frames[SETTLE_FRAMES:])


def _db(power: float, reference: float) -> float:
    return float(10 * np.log10(max(power, 1e-30) / reference))


def thdn_db(output: np.ndarray, rate: int, hz: float) -> float:
    """The residual after fitting a tone of *hz*, against the fitted tone."""
    t = np.arange(len(output)) / rate
    basis = np.column_stack(
        [np.sin(2 * np.pi * hz * t), np.cos(2 * np.pi * hz * t), np.ones_like(t)]
    )
    coefficients, *_ = np.linalg.lstsq(basis, output, rcond=None)
    fitted = basis[:, :2] @ coefficients[:2]
    residual = output - basis @ coefficients
    return _db(float(np.mean(residual**2)), float(np.mean(fitted**2)))


def level_db(output: np.ndarray, reference: np.ndarray) -> float:
    return _db(float(np.mean(output**2)), float(np.mean(reference**2)))


def image_db(output: np.ndarray, rate: int, above_hz: float) -> float:
    """The output's energy above *above_hz*, against all of it."""
    spectrum = np.abs(np.fft.rfft(output * np.hanning(len(output)))) ** 2
    hz = np.fft.rfftfreq(len(output), 1 / rate)
    return _db(float(spectrum[hz > above_hz].sum()), float(spectrum.sum()))


def alias_tone_hz(src: int, dst: int) -> float:
    """A tone a third of the way from the target's Nyquist frequency to the
    source's: what a downsampling should remove, its alias inside the band."""
    return dst / 2 + (src - dst) / 6


def _pair(provider: ResamplerProvider, src: int, dst: int) -> dict[str, list[float]]:
    tone = _tone(src, TONE_HZ)
    output, costs = _resample(provider, tone, src, dst)
    figures = {"thdn_db": [thdn_db(output, dst, TONE_HZ)], "us_per_frame": costs}
    if dst < src:
        high = _tone(src, alias_tone_hz(src, dst))
        aliased, _ = _resample(provider, high, src, dst)
        figures["alias_db"] = [level_db(aliased, high)]
    else:
        figures["image_db"] = [image_db(output, dst, src / 2)]
    return figures


def measure() -> Callable[[], dict[str, list[float]]]:
    """One pass: every pair through each default resampler."""

    def run() -> dict[str, list[float]]:
        out: dict[str, list[float]] = {}
        for name, provider in _providers().items():
            for src, dst in PAIRS:
                for figure, values in _pair(provider, src, dst).items():
                    out[f"{name} {src}->{dst} {figure}"] = values
        return out

    return run
