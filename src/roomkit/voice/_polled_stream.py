"""A PortAudio stream served by a thread, through PortAudio's own buffer.

A callback in Python waits for the GIL, and the device does not: while one C call
or garbage collection holds it 45 ms, CoreAudio drops what the microphone
captures and plays a hole, and sets no status flag for either. PortAudio's buffer
is filled and emptied outside Python, and it does report when it ran over or dry.
"""

from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from roomkit.voice._device_clock import CountedClock

logger = logging.getLogger("roomkit.voice.local")

_STOP_S = 2.0
"""How long stopping waits for the block being handled."""


class PolledStream(ABC):
    """Serves *stream* from a thread that only moves what the buffer can take or
    give at once: a blocking read never returns once its stream is stopped or its
    device gone.

    Args:
        on_failed: Called on the thread when the device is gone.
    """

    def __init__(
        self,
        stream: Any,
        sample_rate: int,
        *,
        name: str,
        on_failed: Callable[[], None] | None = None,
    ) -> None:
        self._stream = stream
        self._rate = sample_rate
        self._name = name
        self._on_failed = on_failed
        self._clock = CountedClock(sample_rate)
        self._stopping = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"roomkit-{name}", daemon=True)

    def start(self) -> None:
        try:
            self._stream.start()
        except Exception:
            self._stream.close()
            raise
        self._thread.start()

    def stop(self) -> None:
        """Stop serving the stream, then close it."""
        self._stopping.set()
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(_STOP_S)
            if self._thread.is_alive():
                logger.warning("The %s is still handling a block", self._name)
        try:
            self._stream.abort()
        finally:
            self._stream.close()

    def _run(self) -> None:
        wait = 0.0
        while not self._stopping.wait(wait):
            try:
                wait = self.poll()
            except Exception:
                if not self._stopping.is_set():
                    logger.exception("The %s stopped", self._name)
                    if self._on_failed is not None:
                        self._on_failed()
                return

    @abstractmethod
    def poll(self) -> float:
        """Move what the buffer allows; returns how long until the next look."""
