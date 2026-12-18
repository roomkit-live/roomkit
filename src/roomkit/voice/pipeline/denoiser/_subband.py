"""Stereo subband projection. Imported only when playback suppression is selected."""

from __future__ import annotations

import numpy as np

_HOP = 320
_SIZE = 4 * _HOP
_BINS = _SIZE // 2 + 1
_WINDOW = np.sqrt(np.hanning(_SIZE + 1)[:-1])
_HISTORY = 20 * _HOP
_TAPER = np.hanning(_HISTORY)
_DECAY = np.exp(-0.02)  # one-second time constant
_BASIS = 8  # four overlapping spectra of each of the mid and side signals
_RIDGE = np.eye(_BASIS) * 0.004


def _pcm(samples: np.ndarray) -> bytes:
    return np.clip(np.rint(samples * 32768), -32768, 32767).astype("<i2").tobytes()


def _power(spectrum: np.ndarray) -> np.ndarray:
    power = np.abs(spectrum) ** 2
    # Smooth adjacent bins without wrapping the high end into DC.
    return np.convolve(np.pad(power, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")


class SubbandFilter:
    """One capture stream. Slots are 20 ms, analysis windows are 80 ms."""

    def __init__(self, gain_db: float) -> None:
        self._gain = 10 ** (gain_db / 20)
        self._mic = np.zeros(_HISTORY)
        self._ref = np.zeros((_HISTORY, 2))
        self._blocks = 0
        self._lag: int | None = None
        self._misses = 0
        self._tail = np.zeros(_SIZE)

    def _reset_model(self) -> None:
        self._aligned = np.zeros((_SIZE, 2))
        self._spectra = np.zeros((_BINS, 2, 4), complex)
        self._cov = np.zeros((_BINS, _BASIS, _BASIS), complex)
        self._cross = np.zeros((_BINS, _BASIS, 1), complex)
        self._removed = np.zeros((60, _BINS))
        self._log_ratio = np.full((75, _BINS), np.log(3.0))

    def _align(self) -> None:
        signal = np.fft.rfft(self._mic * _TAPER, 8192)
        ref = np.fft.rfft(self._ref * _TAPER[:, None], 8192, axis=0)
        cross = signal[:, None] * ref.conj()
        correlation = np.fft.irfft(cross / (abs(cross) + 1e-4), axis=0)
        peaks = np.abs(correlation[:2600]).max(axis=1)
        lag = int(peaks.argmax())
        # Keep the fit when adjacent peaks exchange places.
        if peaks[lag] <= 0.11:
            self._misses += 1
            if self._misses >= 10:
                self._lag = None
            return
        self._misses = 0
        if self._lag is None or abs(self._lag - lag) > 12:
            self._lag = lag
            self._reset_model()

    def _cancel(self, mic: np.ndarray) -> np.ndarray:
        left, right = self._aligned.T
        mid_side = np.stack((left + right, left - right), axis=1) * 0.5
        self._spectra[:, :, 1:] = self._spectra[:, :, :-1]
        self._spectra[:, :, 0] = np.fft.rfft(mid_side * _WINDOW[:, None], axis=0)
        x = self._spectra.reshape(_BINS, _BASIS)
        # Fit a small stereo transfer function per frequency. Reduce the
        # influence of bins dominated by sounds absent from playback.
        weight = 1 / (np.mean(abs(x) ** 2, axis=1) + 0.1 * abs(mic) ** 2 + 0.001)
        obs = x.conj()[:, :, None] * weight[:, None, None]
        self._cov *= _DECAY
        self._cov += obs * x[:, None, :]
        self._cross *= _DECAY
        self._cross += obs * mic[:, None, None]
        scale = self._cov.trace(axis1=1, axis2=2).real / _BASIS + 0.01
        fit = np.linalg.solve(self._cov + scale[:, None, None] * _RIDGE, self._cross)
        return np.asarray(mic - (x * fit[:, :, 0]).sum(axis=1))

    def _suppress(self, error: np.ndarray, removed: np.ndarray) -> np.ndarray:
        # Estimate how much of the removed music still leaks into each bin.
        self._removed[1:] = self._removed[:-1]
        self._removed[0] = _power(removed)
        recent = self._removed[:3].mean(axis=0)
        floor = self._removed.mean(axis=0) * 0.02 + 1e-8
        power = _power(error)
        self._log_ratio[1:] = self._log_ratio[:-1]
        self._log_ratio[0] = np.log(np.clip(power / (recent + floor), 1e-6, 3))
        leakage = recent * np.exp(self._log_ratio.mean(axis=0))
        mask = power / (power + 2 * leakage + 1e-10)
        return error * np.maximum(0.025, mask**2)

    def process(self, playback: bytes | None, microphone: bytes) -> bytes:
        """Preserve the dry delay line even while re-acquiring a lost reference."""
        if playback is None or not any(playback):
            if self._blocks:
                self._ref.fill(0)
                self._blocks = 0
                self._lag = None
        else:
            if self._blocks >= 20 and self._blocks % 5 == 0:
                self._align()
            self._blocks += 1
            self._ref[:-_HOP] = self._ref[_HOP:]
            self._ref[-_HOP:] = np.frombuffer(playback, "<i2").reshape(-1, 2) / 32768.0
        self._mic[:-_HOP] = self._mic[_HOP:]
        self._mic[-_HOP:] = np.frombuffer(microphone, "<i2") / 32768.0
        samples = self._mic[-_SIZE:]
        if self._lag is None:
            # Keep the synthesis window primed at unity while bypassing.
            self._tail += samples * _WINDOW**2 * 0.5
            out = samples[:_HOP]
        else:
            mic = np.fft.rfft(samples * _WINDOW)
            # One early block allows for path changes. Never read ahead.
            end = _HISTORY - max(self._lag - _HOP, 0)
            self._aligned[:-_HOP] = self._aligned[_HOP:]
            self._aligned[-_HOP:] = self._ref[end - _HOP : end]
            error = self._cancel(mic)
            clean = self._suppress(error, mic - error)
            self._tail += np.fft.irfft(clean) * _WINDOW * 0.5
            out = self._tail[:_HOP] * self._gain
            large = np.abs(out) > 0.5
            excess = np.abs(out[large]) - 0.5
            out[large] = np.sign(out[large]) * (0.5 + 0.4 * np.tanh(excess / 0.4))
        self._tail[:-_HOP] = self._tail[_HOP:]
        self._tail[-_HOP:] = 0
        return _pcm(out)
