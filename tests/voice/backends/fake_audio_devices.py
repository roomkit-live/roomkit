"""A microphone and a speaker as PortAudio buffers them, for tests that open none."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock


class FakeMic:
    """``sounddevice.RawInputStream`` without a callback: what is put in is read out.

    Like the real one, it has nothing more to give once stopped; unlike it, a read
    past what it holds raises instead of never returning.
    """

    def __init__(self, *, channels: int = 1, **kwargs: Any) -> None:
        self.kwargs = {"channels": channels, **kwargs}
        self.width = channels * 2
        self.held = bytearray()
        self.overflowed = False
        self.calls: list[str] = []

    @property
    def read_available(self) -> int:
        return len(self.held) // self.width

    def read(self, frames: int) -> tuple[bytes, bool]:
        if frames > self.read_available:
            raise AssertionError("this read would have blocked")
        data = bytes(self.held[: frames * self.width])
        del self.held[: frames * self.width]
        overflowed, self.overflowed = self.overflowed, False
        return data, overflowed

    def start(self) -> None:
        self.calls.append("start")

    def abort(self) -> None:
        self.calls.append("abort")

    def close(self) -> None:
        self.calls.append("close")


class FakeSpeaker:
    """``sounddevice.RawOutputStream`` without a callback: a buffer full of silence
    at first, which plays when the test says so."""

    def __init__(self, *, size: int = 2048, latency: float = 0.0, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.size = size
        self.width = kwargs.get("channels", 1) * 2
        self.latency = latency
        self.held = bytearray(size * self.width)
        self.played = bytearray()
        self.dry = False
        self.start, self.stop, self.abort, self.close = (MagicMock() for _ in range(4))

    @property
    def write_available(self) -> int:
        return self.size - len(self.held) // self.width

    def write(self, data: bytes) -> bool:
        if len(data) // self.width > self.write_available:
            raise AssertionError("this write would have blocked")
        self.held += data
        dry, self.dry = self.dry, False
        return dry

    def play(self, frames: int) -> None:
        """The device takes *frames*: a hole for those the buffer does not have."""
        data = self.held[: frames * self.width]
        del self.held[: frames * self.width]
        self.dry = self.dry or len(data) < frames * self.width
        self.played += data + bytes(frames * self.width - len(data))
