"""The sinc resampler's NumPy path: the kernel as a matrix product per frame.

A conversion's outputs come in cycles of ``up`` samples, each cycle reading
``down`` inputs further on. Every cycle's outputs are then one window of the
input times a fixed bank (the cycle's phases, each at its offset), so a frame
is one product of the input's overlapping windows, a strided view, with that
bank. A conversion whose bank would be too large (rates close to coprime, many
phases per cycle) gathers each output's taps instead.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.lib.stride_tricks import as_strided

from roomkit.voice.pipeline.resampler._sinc_kernel import (
    BETA,
    SincKernel,
    StreamPlan,
)

_DTYPES: dict[int, type[np.int8] | type[np.int16] | type[np.int32]] = {
    1: np.int8,
    2: np.int16,
    4: np.int32,
}
# Past this many weights in a bank, gathering the taps costs less.
_MAX_BANK = 1 << 18


@lru_cache(maxsize=64)
def _table(kernel: SincKernel) -> np.ndarray:
    """``table[p, k]``, as ``phase_rows``: each phase's weights, summing to one."""
    p = np.arange(kernel.up, dtype=np.float64)[:, None]
    k = np.arange(kernel.taps, dtype=np.float64)[None, :]
    t = p / kernel.up + kernel.half - 1 - k
    inside = np.abs(t) < kernel.reach
    ratio = np.where(inside, t / kernel.reach, 0.0)
    window = np.i0(BETA * np.sqrt(1.0 - ratio * ratio)) / np.i0(BETA)
    weights = np.where(inside, np.sinc(2.0 * kernel.cutoff * t) * window, 0.0)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights.astype(np.float32)


@lru_cache(maxsize=64)
def _bank(kernel: SincKernel) -> np.ndarray | None:
    """``bank[s, r]``: the weight of a cycle's window sample ``s`` for its output ``r``.

    One column for a cycle of one output, so the product is a matrix-vector
    one: a matrix-matrix product of one column spreads over BLAS threads.
    """
    rows = (kernel.up - 1) * kernel.down // kernel.up + kernel.taps
    if rows * kernel.up > _MAX_BANK:
        return None
    table = _table(kernel)
    bank = np.zeros((rows, kernel.up), dtype=np.float32)
    for r in range(kernel.up):
        base, phase = divmod(r * kernel.down, kernel.up)
        bank[base : base + kernel.taps, r] = table[phase]
    return bank[:, 0].copy() if kernel.up == 1 else bank


class NumpySincStream:
    """One stream's history and plan, filtered with NumPy."""

    def __init__(self, kernel: SincKernel, channels: int) -> None:
        self._plan = StreamPlan(kernel)
        self._bank = _bank(kernel)
        self._history = np.zeros((channels, -self._plan.start), dtype=np.float32)

    def push(self, samples: np.ndarray) -> np.ndarray:
        """Take ``samples[channel, i]``; give the outputs they complete, alike."""
        plan = self._plan
        n = samples.shape[1]
        count = plan.outputs_after(n)
        held = self._history.shape[1] + n
        pad = self._padding(count, held)
        parts = [self._history, samples.astype(np.float32, copy=False)]
        if pad:
            # The last cycle's outputs past the ones given reach into inputs
            # not taken yet: zeros, for outputs that are dropped.
            parts.append(np.zeros((samples.shape[0], pad), dtype=np.float32))
        buf = np.concatenate(parts, axis=1)
        if count == 0:
            out = np.empty((buf.shape[0], 0), dtype=np.float32)
        elif self._bank is None:
            out = self._gather(buf, count)
        else:
            out = self._product(buf, count, self._bank)
        drop = plan.advance(n, count)
        self._history = buf[:, drop:held].copy()
        return out

    def drain(self) -> np.ndarray:
        """The outputs still owed at the stream's end, with silence as look-ahead."""
        zeros, owed = self._plan.remaining()
        silence = np.zeros((self._history.shape[0], zeros), dtype=np.float32)
        return self.push(silence)[:, :owed]

    def _cycles(self, count: int) -> tuple[int, int]:
        """The first cycle holding this call's outputs, and the cycle past the last."""
        up, first = self._plan.kernel.up, self._plan.first_output()
        return first // up, -(-(first + count) // up)

    def _padding(self, count: int, held: int) -> int:
        """The zeros the product reads past the *held* inputs, for *count* outputs."""
        if self._bank is None or count == 0:
            return 0
        lo, hi = self._cycles(count)
        need = (hi - lo - 1) * self._plan.kernel.down + self._bank.shape[0]
        return max(0, need - held)

    def _product(self, buf: np.ndarray, count: int, bank: np.ndarray) -> np.ndarray:
        kernel = self._plan.kernel
        lo, hi = self._cycles(count)
        skip = self._plan.first_output() - lo * kernel.up
        shape, step = (hi - lo, bank.shape[0]), buf.itemsize
        out = np.empty((buf.shape[0], count), dtype=np.float32)
        for ch, line in enumerate(buf):
            windows = as_strided(
                line, shape=shape, strides=(kernel.down * step, step), writeable=False
            )
            # One phase: a matrix-vector product, which BLAS runs on this
            # thread. Several: NumPy's own loop over the overlapping windows,
            # which a matrix-matrix product would copy and may spread over
            # BLAS threads.
            product = np.dot(windows, bank) if bank.ndim == 1 else windows @ bank
            out[ch] = product.ravel()[skip : skip + count]
        return out

    def _gather(self, buf: np.ndarray, count: int) -> np.ndarray:
        plan = self._plan
        kernel = plan.kernel
        m = np.arange(plan.first_output(), plan.first_output() + count) * kernel.down
        base, phase = np.divmod(m, kernel.up)
        index = (base - kernel.half + 1 - plan.start)[:, None] + np.arange(kernel.taps)
        weights = _table(kernel)[phase]
        return np.stack([np.einsum("ij,ij->i", line[index], weights) for line in buf])


def width_scale(width: int, target_width: int) -> float:
    """What a sample of *width* is multiplied by to be in *target_width*'s units."""
    return ((1 << (target_width * 8 - 1)) - 1) / ((1 << (width * 8 - 1)) - 1)


def decode(
    data: bytes, width: int, channels: int, target_channels: int, target_width: int
) -> np.ndarray:
    """PCM bytes as ``samples[channel, i]``, at the target's channels and in its units."""
    pcm = np.frombuffer(data, dtype=_DTYPES[width])
    if channels == 2 and target_channels == 1:
        pcm = (pcm[0::2].astype(np.float32) + pcm[1::2]) / 2
    elif channels == 1 and target_channels == 2:
        pcm = np.repeat(pcm, 2)
    samples = pcm.reshape(-1, target_channels).T.astype(np.float32)
    if width != target_width:
        samples *= np.float32(width_scale(width, target_width))
    return samples


def encode(samples: np.ndarray, width: int, target_width: int) -> bytes:
    """``samples[channel, i]`` as interleaved PCM of *target_width*, rounded and clipped."""
    info = np.iinfo(_DTYPES[target_width])
    # Rounded in float64: a float32 can round 2**31 - 1 up, past int32.
    values = samples.T.ravel().astype(np.float64)
    if width != target_width:
        values *= width_scale(width, target_width)
    out = np.rint(values)
    return np.clip(out, info.min, info.max).astype(_DTYPES[target_width]).tobytes()
