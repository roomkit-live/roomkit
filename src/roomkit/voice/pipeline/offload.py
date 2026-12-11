"""Per-stream serialized offload of inbound DSP onto a thread pool.

The inbound stage chain (resampler → AEC → denoiser → VAD → …) is CPU
work that otherwise runs on the event-loop thread, once per 20 ms frame
per session: the process's call ceiling is one core, and one slow stage
delays every other session's audio and all message traffic with it.

:class:`InboundFrameOffload` moves that chain onto a small thread pool
while keeping the one ordering that matters: frames of a given stream
are processed FIFO, one at a time — a per-stream queue is drained by at
most one worker at any moment, and only *which* streams run in parallel
is decided by the pool. The native stages release the GIL (ctypes,
onnxruntime, numpy), so pool threads yield real multi-core parallelism,
and the per-stream stage locks (e.g. Speex's) already make the stages
safe against the outbound path's ``feed_reference``.

Backpressure is per stream and bounded: when a stream's queue is full
the OLDEST frame is dropped and counted — late audio is worthless audio,
and a stalled consumer must never grow memory or hold the pool hostage.
Audio a session's start retains (RFC §12.4: what arrives while its provider
connects, a capture source's replay included, §12.12) is late by design and
arrives at once: each retained frame widens its stream's bound by one, so what
was said before the session is processed whole, and what is said while it
catches up too. Once the retained frames have been processed, each frame
processed narrows the bound back by one, and the queue is trimmed to it: a pool
slower than real time, whose queue never empties, returns to the live bound
instead of keeping the start's latency for the rest of the session.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

logger = logging.getLogger("roomkit.voice.pipeline")

# Frames buffered per stream before drop-oldest kicks in (~1.3 s @ 20 ms).
_DEFAULT_MAX_QUEUED_FRAMES = 64

# How many drops between WARNING lines, per stream.
_DROP_LOG_INTERVAL = 50

# Queued work, arguments, retention flag and its position among frames and snapshots.
_Frame = tuple[Callable[..., Any], tuple[Any, ...], bool, int]


class InboundFrameOffload:
    """Runs per-stream frame work on a thread pool, FIFO within a stream."""

    def __init__(
        self,
        threads: int,
        *,
        max_queued_frames: int = _DEFAULT_MAX_QUEUED_FRAMES,
    ) -> None:
        if threads < 1:
            raise ValueError(f"threads must be >= 1, got {threads}")
        self._pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="roomkit-dsp")
        self._lock = threading.Lock()
        self._pending: dict[str, deque[_Frame]] = {}
        self._sequence = itertools.count()
        self._boundaries: dict[str, deque[tuple[int, Callable[[], None]]]] = {}
        self._active: set[str] = set()
        self._dropped: dict[str, int] = {}
        # Replayed frames still queued, per stream.
        self._retained: dict[str, int] = {}
        # Frames the stream's bound is widened by, per stream.
        self._widened: dict[str, int] = {}
        self._max_queued = max_queued_frames
        self._closed = False

    def submit(
        self, stream: str, fn: Callable[..., Any], *args: Any, retained: bool = False
    ) -> None:
        """Queue ``fn(*args)`` for *stream*; safe from any thread.

        A *retained* frame is one the session's start retains (RFC §12.4),
        not live: the stream may hold one more, until the retained frames
        have been processed and as many frames after them.
        """
        with self._lock:
            if self._closed:
                return
            dq = self._pending.setdefault(stream, deque())
            if retained:
                self._retained[stream] = self._retained.get(stream, 0) + 1
                self._widened[stream] = self._widened.get(stream, 0) + 1
            while len(dq) >= self._max_queued + self._widened.get(stream, 0):
                self._drop_oldest(stream, dq)
            dq.append((fn, args, retained, next(self._sequence)))
            if stream in self._active:
                return
            self._active.add(stream)
        self._pool.submit(self._drain, stream)

    async def at_boundary[T](self, stream: str, snapshot: Callable[[], T]) -> T:
        """Run a snapshot on the caller's loop between past and future frames of this stream."""
        loop = asyncio.get_running_loop()
        result: asyncio.Future[T] = loop.create_future()

        def finish() -> None:
            if result.done():
                return
            try:
                result.set_result(snapshot())
            except Exception as exc:
                result.set_exception(exc)

        self.call_at_boundary(stream, loop, finish)
        return await result

    def call_at_boundary(
        self, stream: str, loop: asyncio.AbstractEventLoop, fn: Callable[[], None]
    ) -> None:
        """Call *fn* on *loop* between past and future frames of this stream."""

        def post() -> None:
            try:
                loop.call_soon_threadsafe(fn)
            except RuntimeError:
                if not loop.is_closed():
                    raise

        with self._lock:
            if stream in self._pending:
                self._boundaries.setdefault(stream, deque()).append((next(self._sequence), post))
            else:
                # Processed-frame callbacks may already be queued on the loop.
                post()

    def _post_boundaries(self, stream: str, frames: deque[_Frame] | None) -> None:
        """Schedule snapshots after earlier frame callbacks, including after queue drops."""
        cuts = self._boundaries.get(stream)
        if cuts is None:
            return
        while cuts and (not frames or cuts[0][0] < frames[0][3]):
            _, post = cuts.popleft()
            post()
        if not cuts:
            del self._boundaries[stream]

    def _drop_oldest(self, stream: str, dq: deque[_Frame]) -> None:
        """Drop *stream*'s oldest queued frame and count it. Lock held."""
        _, _, retained, _ = dq.popleft()
        if retained:
            self._retained[stream] -= 1
        drops = self._dropped.get(stream, 0) + 1
        self._dropped[stream] = drops
        if drops % _DROP_LOG_INTERVAL == 1:
            logger.warning(
                "Inbound DSP queue full for stream %s: dropped %d frame(s) "
                "— the pool cannot keep up with this stream's frame rate",
                stream,
                drops,
            )

    def _account_processed(self, stream: str, retained: bool) -> None:
        """A frame of *stream* left the queue for processing. Lock held.

        Once no retained frame is queued, each frame processed narrows the
        bound back by one, so the widening ends on a queue that never empties.
        """
        if retained:
            self._retained[stream] -= 1
        elif not self._retained.get(stream) and self._widened.get(stream):
            self._widened[stream] -= 1

    def _drain(self, stream: str) -> None:
        """Process *stream*'s queue to exhaustion. One drainer per stream."""
        while True:
            with self._lock:
                dq = self._pending.get(stream)
                self._post_boundaries(stream, dq)
                if not dq:
                    self._active.discard(stream)
                    self._pending.pop(stream, None)
                    self._retained.pop(stream, None)
                    self._widened.pop(stream, None)
                    return
                fn, args, retained, _ = dq.popleft()
                self._account_processed(stream, retained)
            try:
                fn(*args)
            except Exception:
                logger.exception("Inbound DSP failed for stream %s", stream)

    def release(self, stream: str) -> None:
        """Drop everything still queued for a stream that went away."""
        with self._lock:
            self._pending.pop(stream, None)
            self._post_boundaries(stream, None)
            self._dropped.pop(stream, None)
            self._retained.pop(stream, None)
            self._widened.pop(stream, None)

    def dropped(self, stream: str) -> int:
        """Frames dropped for *stream* since it appeared."""
        with self._lock:
            return self._dropped.get(stream, 0)

    def wait_idle(self, *, timeout: float = 5.0) -> bool:
        """Block until every queue is empty and no drainer runs.

        A test/shutdown helper — the frame path never calls it.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                if not self._active and not any(self._pending.values()):
                    return True
            time.sleep(0.002)
        return False

    def shutdown(self, *, timeout: float = 5.0) -> None:
        """Refuse new frames, finish what is queued (bounded by *timeout*), stop.

        Refused first: a backend still delivering would otherwise keep the
        queues from ever emptying, and the drain would last its whole timeout.
        """
        with self._lock:
            self._closed = True
        if not self.wait_idle(timeout=timeout):
            # Pending frames can no longer make the deadline. Release their snapshots
            # even if every worker is still occupied with a different microphone.
            with self._lock:
                self._pending.clear()
                for stream in tuple(self._boundaries):
                    self._post_boundaries(stream, None)
        self._pool.shutdown(wait=False)
