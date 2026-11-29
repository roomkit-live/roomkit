"""The windowed-sinc kernel the sinc resampler filters with, and its stream plan.

Both of the resampler's paths, NumPy and pure Python, filter with the same
kernel and walk a stream the same way; only the arithmetic differs. This module
holds what they share: the kernel's design and the bookkeeping that says which
output samples a frame completes.

The kernel is a Kaiser-windowed sinc low-pass at the lower of the two rates. A
conversion from ``src`` to ``dst`` Hz is the rational ratio ``up / down``; the
output sample ``m`` sits at input position ``m * down / up``: an integer base,
and one of ``up`` fractional phases, each with its own row of weights.

The stream is delayed by the kernel's reach, a millisecond or two, not by a
frame: every call returns as many samples as its frame's duration holds at the
target rate, and what the end of a frame cannot complete yet (the kernel
reaches past its last input) comes with the next frame, or with ``flush``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

# The cutoff, a fraction of the lower rate: the -6 dB point at 88 % of its
# Nyquist frequency. With the default 16 taps the Kaiser window's transition
# (about 0.12 of the rate) then ends at the Nyquist frequency itself, where
# what the target rate cannot carry would fold back into the band.
CUTOFF = 0.44
# The Kaiser window's shape: about 60 dB of stopband.
BETA = 6.0
# A kernel past these would cost more per frame, or more memory, than a stream
# can spend: rates that far apart (a downsampling past about 31 to 1 at the
# default 16 taps, fewer with more taps), or that close to coprime, are
# converted by linear interpolation instead. Every pair of the usual rates
# (8 to 96 kHz, 11025 Hz and its multiples among them) fits at 16 taps.
MAX_TAPS = 1024
MAX_TABLE = 1 << 16


class KernelTooLargeError(ValueError):
    """The two rates are too far apart, or too close to coprime, for a table."""


@dataclass(frozen=True)
class SincKernel:
    """One conversion's kernel: ``dst / src`` as ``up / down``, and its reach."""

    up: int
    """Output samples per cycle (``dst / gcd``)."""
    down: int
    """Input samples per cycle (``src / gcd``)."""
    half: int
    """The kernel reaches ``half`` input samples past an output's base."""
    delay: int
    """Output samples the stream is delayed by: the kernel's reach, at ``dst``."""
    reach: float
    """The window's half-length, in input samples."""
    cutoff: float
    """The sinc's cutoff, in cycles per input sample."""

    @property
    def taps(self) -> int:
        """Weights per phase: input ``base - half + 1 + k`` for ``k`` below it."""
        return 2 * self.half

    def offset(self, k: int, phase: int) -> float:
        """How far input ``base - half + 1 + k`` is from an output of *phase*."""
        return phase / self.up + self.half - 1 - k


@lru_cache(maxsize=64)
def design(src: int, dst: int, taps: int) -> SincKernel:
    """The kernel converting *src* Hz to *dst* Hz, *taps* samples of the lower rate each side.

    Raises:
        KernelTooLargeError: when its table would not fit a frame's budget.
    """
    g = math.gcd(src, dst)
    up, down = dst // g, src // g
    low = min(src, dst)
    reach = taps * src / low
    half = math.floor(reach) + 1
    if 2 * half > MAX_TAPS or up * 2 * half > MAX_TABLE:
        raise KernelTooLargeError(
            f"{src} Hz to {dst} Hz needs a {2 * half}-tap kernel in {up} phases"
        )
    # The newest input an output needs is ``base + half``: delaying the stream
    # by that many inputs, counted at the output rate, keeps every output a
    # frame gives within the inputs it has.
    delay = -(-half * up // down)
    return SincKernel(
        up=up, down=down, half=half, delay=delay, reach=reach, cutoff=CUTOFF * low / src
    )


def bessel_i0(x: float) -> float:
    """The modified Bessel function of order 0, by its power series."""
    term = total = 1.0
    k = 1
    while term > 1e-17 * total:
        term *= (x / (2 * k)) ** 2
        total += term
        k += 1
    return total


_I0_BETA = bessel_i0(BETA)


def _weight(t: float, kernel: SincKernel) -> float:
    """The kernel at *t* input samples from an output's position."""
    if abs(t) >= kernel.reach:
        return 0.0
    x = 2.0 * kernel.cutoff * t
    sinc = 1.0 if x == 0.0 else math.sin(math.pi * x) / (math.pi * x)
    ratio = t / kernel.reach
    return sinc * bessel_i0(BETA * math.sqrt(1.0 - ratio * ratio)) / _I0_BETA


@lru_cache(maxsize=64)
def phase_rows(kernel: SincKernel) -> tuple[tuple[float, ...], ...]:
    """``rows[p][k]``: the weight of input ``base - half + 1 + k`` for phase ``p``.

    Each row sums to one: a constant level comes out unchanged whatever the
    phase, so no ripple at the cycle's rate rides on it.
    """
    rows = []
    for p in range(kernel.up):
        row = [_weight(kernel.offset(k, p), kernel) for k in range(kernel.taps)]
        total = sum(row)
        rows.append(tuple(w / total for w in row))
    return tuple(rows)


@dataclass
class StreamPlan:
    """Where one stream is: inputs taken, outputs given, and the history it keeps.

    Counted from a cycle boundary that moves forward with the stream, so the
    numbers stay small however long the stream runs.
    """

    kernel: SincKernel
    taken: int = 0
    """Input samples taken since the cycle boundary."""
    given: int = 0
    """Output samples given since the cycle boundary, the delay's included."""
    start: int = 0
    """The input index of the history's first sample."""

    def __post_init__(self) -> None:
        # Before the stream, the history is the zeros the first outputs'
        # kernels reach back into.
        self.start = self.window_start(self.first_output())

    def first_output(self) -> int:
        """The output, counted without the delay, the next call starts at."""
        return self.given - self.kernel.delay

    def window_start(self, m: int) -> int:
        """The first input the cycle holding output *m* reaches back to."""
        k = self.kernel
        return (m // k.up) * k.down - k.half + 1

    def outputs_after(self, n: int) -> int:
        """How many outputs a call taking *n* more inputs gives."""
        k = self.kernel
        return (self.taken + n) * k.up // k.down - self.given

    def advance(self, n: int, given: int) -> int:
        """Record a call: *n* inputs taken, *given* outputs given.

        Returns how many of the history's leading samples the next call no
        longer reaches, and moves the cycle boundary up to that call's first
        cycle.
        """
        k = self.kernel
        self.taken += n
        self.given += given
        m = self.first_output()
        drop = self.window_start(m) - self.start
        cycles = m // k.up
        self.taken -= cycles * k.down
        self.given -= cycles * k.up
        self.start = self.window_start(self.first_output())
        return drop

    def remaining(self) -> tuple[int, int]:
        """What ``flush`` gives: the zeros to take, and the outputs still owed.

        Owed are the outputs up to the input's end whose kernels reach past
        it; the zeros are as many inputs as they need.
        """
        k = self.kernel
        end = -(-self.taken * k.up // k.down)
        owed = end - self.first_output()
        zeros = -(-(self.given + owed) * k.down // k.up) - self.taken
        return max(zeros, 0), owed
