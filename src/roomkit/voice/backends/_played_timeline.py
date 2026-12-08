"""What the speaker played, kept by the time the device took it (RFC §12.3.4).

An echo canceller needs, with each captured frame, the audio that was playing
while it was captured. Both devices' samples are counted (``CountedClock``), so a
frame and its reference stay the same distance apart whenever Python gets to
them, and what one device lost is skipped or silent on the other's side.
"""

from __future__ import annotations

import threading

_KEPT_S = 2.0
"""Played audio kept: a frame captured longer ago reads as silence."""


class _Position:
    """Where a stream's blocks go, in whole samples.

    Dates that follow one another give positions that do: rounding each would
    move some by a sample.
    """

    def __init__(self, sample_rate: int) -> None:
        self._rate = sample_rate
        self._next: int | None = None

    def take(self, at: float, samples: int) -> int:
        """The position of a block of *samples* whose first one is at *at*."""
        target = at * self._rate
        if self._next is None or abs(target - self._next) >= 1:
            self._next = round(target)
        position, self._next = self._next, self._next + samples
        return position


class PlayedTimeline:
    """The reference of one stream: written by the speaker, read by the capture."""

    def __init__(self, sample_rate: int, frame_width: int) -> None:
        self._width = frame_width
        self._kept = round(_KEPT_S * sample_rate)
        self._lock = threading.Lock()
        self._written = _Position(sample_rate)
        self._read = _Position(sample_rate)
        self._start = 0  # position of the first sample kept
        self._pcm = bytearray()

    def write(self, pcm: bytes, at: float) -> None:
        """Keep *pcm*, whose first sample the device takes at *at*."""
        with self._lock:
            position = self._written.take(at, len(pcm) // self._width)
            end = self._start + len(self._pcm) // self._width
            if not self._pcm or not self._start <= position <= end + self._kept:
                self._start = position
                self._pcm.clear()
            elif position < end:
                del self._pcm[(position - self._start) * self._width :]
            else:
                self._pcm.extend(bytes((position - end) * self._width))
            self._pcm.extend(pcm)
            excess = len(self._pcm) // self._width - self._kept
            if excess > 0:
                del self._pcm[: excess * self._width]
                self._start += excess

    def read(self, at: float, size: int) -> bytes:
        """The *size* bytes of reference for a frame captured at *at*, silence where
        nothing was played."""
        with self._lock:
            offset = (self._read.take(at, size // self._width) - self._start) * self._width
            before = min(size, max(0, -offset))
            data = bytes(before) + bytes(self._pcm[max(0, offset) : max(0, offset + size)])
        return data + bytes(size - len(data))
