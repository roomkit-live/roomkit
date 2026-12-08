"""When a device captured or played each sample: counted from one date.

An echo canceller compares samples that must stay the same distance apart.
Replayed on a MacBook's own echo, a reference moved by 1 ms every few seconds
left it at -17 dB, against -34 dB left in place; a reference a constant 80 ms off,
or moved by one sample twice a second, cost nothing. So a stream is dated once
and then counted, whatever its later dates say, until the device reports a loss.
"""

from __future__ import annotations

import time
from collections import deque

CAPTURED_AT = "captured_at"
"""``AudioFrame.metadata`` key: ``time.monotonic()`` when the frame's first sample
was captured, counted: frames that follow one another to the sample have dates
that do too, and a gap between two dates is audio the device lost."""

_SETTLING_S = 0.5
"""Audio over which the date is fixed, the earliest seen: a device hands over its
audio by periods of its own, so most blocks come later than they could."""

_STRETCH_S = 0.1
_STRETCHES = 30
"""A drift is read from the earliest date of the last 3 s, kept by stretches."""

_DRIFT_S = 0.005
"""Distance to the clock past which the count follows it. A microphone's own dates
wander by 1 ms over seconds."""

_STEP_EVERY_S = 0.5
"""Between two corrections, of one sample each: 125 ppm at 16 kHz."""


class CountedClock:
    """The date of each sample frame a device's stream handles."""

    def __init__(self, sample_rate: int) -> None:
        self._rate = sample_rate
        # The earliest date of each stretch: frame 0's, read from its own count.
        self._earliest: deque[float] = deque(maxlen=_STRETCHES)
        self._stretch = -1
        self._last: int | None = None  # the last count seen, since the last loss
        self._settled_at: float | None = None  # the count that ends the settling
        self._origin = 0.0
        self._stepped_at = 0

    def look(self, count: int) -> None:
        """The device has handled *count* frames. Call it right after reading the
        count: a wait for the GIL in between can only make the date later, and the
        earliest is kept.

        Only a count that moved says when the device handles its audio: one that
        did not dates the opening of the stream, or the end of a loss.
        """
        date = time.monotonic() - count / self._rate
        last, self._last = self._last, count
        if last is None:
            self._origin = date
        if last is None or count <= last:
            return
        stretch = int(count / (_STRETCH_S * self._rate))
        if stretch != self._stretch or not self._earliest:
            self._stretch = stretch
            self._earliest.append(date)
        elif date < self._earliest[-1]:
            self._earliest[-1] = date
        if self._settled_at is None:
            self._settled_at = count + _SETTLING_S * self._rate
        if count < self._settled_at:
            self._origin = min(self._earliest)
        elif len(self._earliest) == _STRETCHES:
            self._follow(min(self._earliest) - self._origin, count)

    def _follow(self, apart: float, count: int) -> None:
        """Follow a clock *apart* from the count, one sample at a time."""
        if abs(apart) > _DRIFT_S and count - self._stepped_at >= _STEP_EVERY_S * self._rate:
            self._origin += (1 if apart > 0 else -1) / self._rate
            self._stepped_at = count

    def at(self, count: int) -> float:
        """``time.monotonic()`` at which the device handles frame *count*."""
        return self._origin + count / self._rate

    def restart(self) -> None:
        """The device reported a loss: date what follows anew."""
        self._earliest.clear()
        self._settled_at = None
        self._last = None
