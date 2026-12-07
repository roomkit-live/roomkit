"""Windowed sinc interpolation resampler provider."""

from __future__ import annotations

import logging
import operator
import struct
import threading
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from roomkit.voice.audio_frame import AudioFrame
from roomkit.voice.pipeline.resampler._sinc_kernel import (
    KernelTooLargeError,
    SincKernel,
    StreamPlan,
    design,
    phase_rows,
)
from roomkit.voice.pipeline.resampler.base import ResamplerProvider
from roomkit.voice.pipeline.resampler.linear import LinearResamplerProvider

logger = logging.getLogger("roomkit.voice.pipeline.resampler")

_FMT_MAP = {1: "b", 2: "h", 4: "i"}


class _Stream(Protocol):
    """One stream's history, in either path: NumPy arrays or Python lists."""

    def push(self, samples: Any) -> Any: ...

    def drain(self) -> Any: ...


class _PythonSincStream:
    """One stream's history and plan, filtered in pure Python."""

    def __init__(self, kernel: SincKernel, channels: int) -> None:
        self._plan = StreamPlan(kernel)
        self._rows = phase_rows(kernel)
        self._history = [[0.0] * -self._plan.start for _ in range(channels)]

    def push(self, samples: Sequence[list[float]]) -> list[list[float]]:
        """Take ``samples[channel][i]``; give the outputs they complete, alike."""
        plan = self._plan
        n = len(samples[0])
        count = plan.outputs_after(n)
        bufs = [history + line for history, line in zip(self._history, samples, strict=True)]
        out = [self._filter(buf, count) for buf in bufs]
        drop = plan.advance(n, count)
        self._history = [buf[drop:] for buf in bufs]
        return out

    def drain(self) -> list[list[float]]:
        """The outputs still owed at the stream's end, with silence as look-ahead."""
        zeros, owed = self._plan.remaining()
        return [line[:owed] for line in self.push([[0.0] * zeros for _ in self._history])]

    def _filter(self, buf: list[float], count: int) -> list[float]:
        plan = self._plan
        kernel, rows, mul = plan.kernel, self._rows, operator.mul
        # Output m's taps start at input ``base - half + 1``; buf[0] is input
        # ``plan.start``.
        back = kernel.half - 1 + plan.start
        out = []
        for m in range(plan.first_output(), plan.first_output() + count):
            base, phase = divmod(m * kernel.down, kernel.up)
            at = base - back
            out.append(sum(map(mul, rows[phase], buf[at : at + kernel.taps])))
        return out


def _width_scale(width: int, target_width: int) -> float:
    return ((1 << (target_width * 8 - 1)) - 1) / ((1 << (width * 8 - 1)) - 1)


def _decode(
    data: bytes, width: int, channels: int, target_channels: int, target_width: int
) -> list[list[float]]:
    """PCM bytes as ``samples[channel][i]``, at the target's channels and in its units."""
    n = len(data) // width
    pcm: Sequence[float] = struct.unpack(f"<{n}{_FMT_MAP[width]}", data[: n * width])
    if channels == 2 and target_channels == 1:
        pcm = [(left + right) / 2 for left, right in zip(pcm[0::2], pcm[1::2], strict=True)]
        channels = 1
    scale = _width_scale(width, target_width)
    lines = [[s * scale for s in pcm[ch::channels]] for ch in range(channels)]
    return lines * 2 if channels == 1 and target_channels == 2 else lines


def _encode(samples: Sequence[Sequence[float]], width: int, target_width: int) -> bytes:
    """``samples[channel][i]`` as interleaved PCM of *target_width*, rounded and clipped."""
    lo, hi = -(1 << (target_width * 8 - 1)), (1 << (target_width * 8 - 1)) - 1
    scale = _width_scale(width, target_width)
    out = [
        max(lo, min(hi, round(s * scale))) for frame in zip(*samples, strict=True) for s in frame
    ]
    return struct.pack(f"<{len(out)}{_FMT_MAP[target_width]}", *out)


_Path = tuple[
    Callable[[bytes, int, int, int, int], Any],
    Callable[[Any, int, int], bytes],
    Callable[[SincKernel, int], _Stream],
    type[ResamplerProvider],
]


def _path() -> _Path:
    """NumPy's decode, encode, stream and linear fallback where it is, else Python's."""
    try:
        import numpy  # noqa: F401 - only whether it is there
    except ImportError:
        return _decode, _encode, _PythonSincStream, LinearResamplerProvider
    from roomkit.voice.pipeline.resampler import _sinc_numpy
    from roomkit.voice.pipeline.resampler.numpy import NumpyResamplerProvider

    return (
        _sinc_numpy.decode,
        _sinc_numpy.encode,
        _sinc_numpy.NumpySincStream,
        NumpyResamplerProvider,
    )


class SincResamplerProvider(ResamplerProvider):
    """High-quality resampler: a Kaiser-windowed sinc, streamed frame by frame.

    The pipeline's default when a contract is set and NumPy is installed. The
    kernel is a low-pass at the lower of the two rates, its -6 dB point at
    88 % of that rate's Nyquist frequency: a downsampling removes what the
    target rate cannot carry instead of folding it back into the band, and an
    upsampling leaves no image above the source's band.

    Each stream keeps the inputs its kernel still reaches into, so a tone cut
    into frames comes out as the tone converted whole: no click and no phase
    jump at a frame's edge. The price is a delay of the kernel's reach, about
    a millisecond at 16 kHz and two at 8 kHz: a frame gives as many samples
    as its duration holds at the target rate, and ``flush`` gives the few the
    end of a stream's last frame still owes. A frame keeps its
    ``timestamp_ms``, so its audio starts that delay before it.

    With NumPy each frame is a matrix product; without it, the same kernel in
    pure Python, 15 to 50 times slower. A kernel longer than 1024 taps (a
    downsampling of 32 to 1 or more at the default ``taps``), or rates too
    close to coprime for a table of phases, is replaced by linear
    interpolation, with a warning.

    Args:
        taps: The kernel's reach on each side of an output, in samples of the
            lower of the two rates. More taps make a sharper cutoff and less
            alias, for proportionally more work per frame; the default 16
            leaves under -58 dB of alias at the Nyquist frequency.
    """

    def __init__(self, taps: int = 16) -> None:
        if taps < 1:
            raise ValueError(f"taps must be at least 1, got {taps}")
        self._taps = taps
        self._decode, self._encode, self._stream, self._linear = _path()
        # Per-stream, per-direction state: keyed by
        # (stream, src_rate, target_rate, channels).
        #
        # The stream leads the key because the history holds one speaker's
        # audio: without it, the samples kept for Alice would open Bob's
        # output the moment Bob's first frame arrives at the same format, and
        # a conference would hand her voice, and her transcript, to him.
        #
        # One instance serves the pipeline's inbound frames (on a DSP thread,
        # or a backend's capture thread) and its outbound ones (on the event
        # loop) at once, and a stream's release may come from yet another
        # thread: the lock guards the map. A stream's own state is only
        # touched by its frames, which come in order.
        self._state: dict[tuple[str, int, int, int], _Stream] = {}
        self._lock = threading.Lock()
        self._too_far: set[tuple[int, int]] = set()

    @property
    def name(self) -> str:
        return "sinc"

    def resample(
        self,
        frame: AudioFrame,
        target_rate: int,
        target_channels: int,
        target_width: int,
        stream: str,
    ) -> AudioFrame:
        if (
            frame.sample_rate == target_rate
            and frame.channels == target_channels
            and frame.sample_width == target_width
        ):
            return frame
        if frame.sample_width not in _FMT_MAP or target_width not in _FMT_MAP:
            return frame  # unsupported width, pass-through

        sinc: _Stream | None = None
        if frame.sample_rate != target_rate:
            sinc = self._stream_for((stream, frame.sample_rate, target_rate, target_channels))
            if sinc is None:
                return self._linear().resample(
                    frame, target_rate, target_channels, target_width, stream
                )

        # Keep the filter history in a fixed scale across output width changes.
        working_width = 2 if sinc is not None else target_width
        samples = self._decode(
            frame.data, frame.sample_width, frame.channels, target_channels, working_width
        )
        if sinc is not None:
            samples = sinc.push(samples)
        return AudioFrame(
            data=self._encode(samples, working_width, target_width),
            sample_rate=target_rate,
            channels=target_channels,
            sample_width=target_width,
            timestamp_ms=frame.timestamp_ms,
            metadata=dict(frame.metadata),
        )

    def flush(
        self,
        target_rate: int,
        target_channels: int,
        target_width: int,
        stream: str,
    ) -> AudioFrame | None:
        """Give what one stream's kernel still owes, with silence as look-ahead.

        Returns ``None`` if that stream has nothing converted in this
        direction. After flushing, the state entry is deleted so the next
        response starts fresh.

        Scoped to the stream for the same reason the history is: flushing by
        format alone would emit whichever speaker's samples matched first.
        """
        if target_width not in _FMT_MAP:
            raise ValueError(f"Unsupported PCM output width: {target_width}")
        with self._lock:
            state_key = next(
                (
                    key
                    for key in self._state
                    if key[0] == stream and key[2] == target_rate and key[3] == target_channels
                ),
                None,
            )
            if state_key is None:
                return None
            sinc = self._state.pop(state_key)
        data = self._encode(sinc.drain(), 2, target_width)
        if not data:
            return None
        return AudioFrame(
            data=data,
            sample_rate=target_rate,
            channels=target_channels,
            sample_width=target_width,
        )

    def reset(self, stream: str | None = None) -> None:
        """Drop the history buffers — one stream's, or every stream's."""
        with self._lock:
            if stream is None:
                self._state.clear()
                return
            for key in [k for k in self._state if k[0] == stream]:
                del self._state[key]

    def close(self) -> None:
        """Release resources."""
        with self._lock:
            self._state.clear()

    def _stream_for(self, key: tuple[str, int, int, int]) -> _Stream | None:
        """The stream's state, opened on its first frame; ``None`` past any kernel."""
        with self._lock:
            sinc = self._state.get(key)
        if sinc is not None:
            return sinc
        _, src, dst, channels = key
        try:
            kernel = design(src, dst, self._taps)
        except KernelTooLargeError:
            if (src, dst) not in self._too_far:
                self._too_far.add((src, dst))
                logger.warning(
                    "No sinc kernel fits %d Hz to %d Hz: converting it by linear interpolation",
                    src,
                    dst,
                )
            return None
        fresh = self._stream(kernel, channels)
        with self._lock:
            return self._state.setdefault(key, fresh)
