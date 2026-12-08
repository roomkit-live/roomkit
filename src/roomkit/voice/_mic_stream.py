"""The microphone, read from PortAudio's own buffer."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from roomkit.voice._device_clock import CAPTURED_AT
from roomkit.voice._polled_stream import PolledStream
from roomkit.voice.audio_frame import AudioFrame

logger = logging.getLogger("roomkit.voice.local")

_LATENCY_S = 0.05
"""Latency asked of PortAudio, which sizes its buffer by it. Measured on macOS with
20 ms blocks: the buffer holds 256 ms, against 64 ms by default, and is still
filled every 20 ms. From 65 ms on, it is filled less often."""

_POLL_S = 0.002
"""Between two looks at the buffer while a block is due."""

_OVERDUE_S = 0.1
"""A block this late is waited for at the blocks' own pace: the device stopped."""


class MicStream(PolledStream):
    """An open microphone, delivering blocks of PCM-16.

    Args:
        sd: The ``sounddevice`` module.
        on_frame: Called on the reading thread with each block, stamped with
            ``CAPTURED_AT``. After a hold, the blocks it kept come at once.
    """

    def __init__(
        self,
        sd: Any,
        *,
        sample_rate: int,
        channels: int,
        block_frames: int,
        device: int | str | None,
        on_frame: Callable[[AudioFrame], None],
    ) -> None:
        stream = sd.RawInputStream(
            samplerate=sample_rate,
            blocksize=block_frames,
            channels=channels,
            dtype="int16",
            device=device,
            latency=_LATENCY_S,
        )
        super().__init__(stream, sample_rate, name="microphone")
        self._channels = channels
        self._block = block_frames
        self._on_frame = on_frame
        self._taken = 0  # sample frames read so far

    @property
    def latency(self) -> float:
        """Seconds from a block's first sample to its delivery, the device's own
        delay aside. PortAudio reports its whole buffer here (572 ms measured),
        which only a hold fills."""
        return self._block / self._rate

    def poll(self) -> float:
        """Deliver the whole blocks the buffer holds.

        All of them in one read: while another thread computes, each call into
        PortAudio may wait 5 ms for the GIL.
        """
        held = self._stream.read_available
        self._clock.look(self._taken + held)
        frames = held - held % self._block
        if frames:
            data, overflowed = self._stream.read(frames)
            self._deliver(bytes(data))
            if overflowed:
                # What the buffer held came before the loss, what follows after it.
                logger.warning("Mic status: input overflow")
                self._clock.restart()
        due = self._clock.at(self._taken + self._block) - time.monotonic()
        if due < -_OVERDUE_S:
            return self._block / self._rate
        return max(_POLL_S, due - _POLL_S)

    def _deliver(self, data: bytes) -> None:
        size = self._block * self._channels * 2
        for start in range(0, len(data), size):
            captured_at = self._clock.at(self._taken)
            self._taken += self._block
            if self._stopping.is_set():
                return
            try:
                self._on_frame(
                    AudioFrame(
                        data=data[start : start + size],
                        sample_rate=self._rate,
                        channels=self._channels,
                        sample_width=2,
                        metadata={CAPTURED_AT: captured_at},
                    )
                )
            except Exception:
                logger.exception("A microphone block was not delivered")
