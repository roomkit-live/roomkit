"""The speaker, fed through PortAudio's own buffer."""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Callable
from typing import Any

from roomkit.voice._polled_stream import PolledStream

logger = logging.getLogger("roomkit.voice.local")

KEPT_S = 0.085
"""Audio kept in the buffer: how long Python may be held before the speaker plays a
hole, and how long it still plays after a cut."""

_LATENCY_S = 0.03
"""Latency asked on macOS for ``KEPT_S``: the buffer is then 85 ms, and the device
takes from it 0.6 ms at a time, which dates its position to 0.02 ms. From 40 ms
on, it takes 7 ms or more."""

_REFILL_S = 0.01
"""Between two refills: a hold starts with at least this much less than ``KEPT_S``."""

_SIZING_S = 0.002
_SIZED_S = 0.03
"""At the start the buffer is full of silence. Its size is the room there is once
that has been played: looked at every ``_SIZING_S``, until it stays the same for
``_SIZED_S``."""


class SpeakerStream(PolledStream):
    """An open speaker that always has audio to play, silence included.

    Args:
        sd: The ``sounddevice`` module.
        kept_s: Audio to keep in the buffer.
        take: Gives the next frames to play, as many as asked.
        on_written: Called with each piece given to the device and the
            ``time.monotonic()`` at which it takes the piece's first sample,
            before it does.
        on_taken: Called with how many of those frames the device took so far.
        on_failed: Called when the device is gone.
    """

    def __init__(
        self,
        sd: Any,
        *,
        sample_rate: int,
        channels: int,
        device: int | str | None,
        kept_s: float,
        take: Callable[[int], bytes],
        on_written: Callable[[bytes, float], None],
        on_taken: Callable[[int], None],
        on_failed: Callable[[], None],
    ) -> None:
        asked = kept_s
        if sys.platform == "darwin":
            # CoreAudio's buffer is the power of two above twice the latency asked.
            asked = _LATENCY_S if kept_s <= KEPT_S else kept_s / 2
        stream = sd.RawOutputStream(
            samplerate=sample_rate,
            blocksize=0,
            channels=channels,
            dtype="int16",
            device=device,
            latency=asked,
            finished_callback=on_failed,
        )
        super().__init__(stream, sample_rate, name="speaker", on_failed=on_failed)
        self._kept = round(kept_s * sample_rate)
        self._take = take
        self._on_written = on_written
        self._on_taken = on_taken
        self._size = 0
        self._sized_at: float | None = None
        self._grew_at = time.monotonic()
        self._written = 0

    @property
    def latency(self) -> float:
        """Seconds from the device taking a sample to playing it. PortAudio's own
        figure counts the buffer too."""
        size = self._size or self._kept
        return max(0.0, float(self._stream.latency) - size / self._rate)

    def poll(self) -> float:
        free = self._stream.write_available
        if self._sized_at is None:
            return self._measure(free)
        self._clock.look(self._written + free)
        self.report(free)
        self.refill(free)
        return _REFILL_S

    def _measure(self, free: int) -> float:
        now = time.monotonic()
        if free > self._size:
            self._size, self._grew_at = free, now
        elif self._size and now - self._grew_at >= _SIZED_S:
            self._sized_at = now
            return 0.0
        return _SIZING_S

    def report(self, free: int) -> None:
        """Say how far the device is, *free* frames being empty."""
        self._on_taken(max(0, self._written + free - self._size))

    def refill(self, free: int) -> None:
        """Bring the buffer back to what it keeps."""
        frames = min(free, self._kept - (self._size - free))
        if frames <= 0:
            return
        data = self._take(frames)
        underflowed = self._stream.write(data)
        first, self._written = self._written, self._written + frames
        if underflowed:
            # It ran dry before this piece: the hole moved everything from here on.
            if first:
                logger.warning("Speaker status: output underflow")
            self._clock.restart()
            self._clock.look(self._written + self._stream.write_available)
        self._on_written(data, self._clock.at(self._size + first))
