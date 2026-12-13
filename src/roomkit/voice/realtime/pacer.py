"""OutboundAudioPacer — wall-clock pacing for RTP-based transports.

Absorbs jitter from AI providers that stream audio faster than real-time.
Pre-buffers ~80 ms at the start of each response, then paces subsequent
chunks slightly ahead of wall-clock rate with interruptible sleeps.

The pacer maintains a configurable *jitter headroom* — audio is sent a
fixed amount ahead of real-time so the remote endpoint's jitter buffer
always has a safety margin.  Without headroom, asyncio scheduling jitter
can cause the remote jitter buffer to underrun, producing choppy audio.

Pacing sleeps use ``asyncio.sleep()`` (a single ``call_later``) rather
than ``asyncio.wait_for(event.wait(), timeout)`` which creates and
cancels a Task per sleep.  At 50 frames/second the overhead difference
is significant — ``sleep()`` is ~10× lighter.  Interrupts are detected
at frame boundaries (≤ 20 ms latency), which is acceptable for barge-in.

Reusable by any transport that needs outbound pacing (SIP, WebRTC, etc.).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from roomkit.core.task_utils import cancel_and_wait

logger = logging.getLogger("roomkit.voice.realtime.pacer")

# Sentinel strings used as control signals on the queue
_STOP = "STOP"

# How long stop() lets the sender reach the stop signal, behind what it holds,
# before cancelling it.
_STOP_GRACE_S = 2.0


@dataclass
class _ResponseEnd:
    done: asyncio.Future[bool] | None = None


class OutboundAudioPacer:
    """Paces outbound audio to wall-clock rate with pre-buffering.

    Absorbs jitter from AI providers that stream faster than real-time.
    Reusable by any RTP-based transport.

    Args:
        send_fn: Async callable that sends audio bytes to the remote peer.
        sample_rate: Audio sample rate in Hz (e.g. 8000, 16000).
        channels: Number of audio channels (default 1).
        sample_width: Bytes per sample (default 2 for 16-bit PCM).
        prebuffer_ms: Milliseconds of audio to accumulate before first send.
        jitter_headroom_ms: Milliseconds of lead to maintain over wall-clock.
            The pacer sends audio this far ahead of real-time so the remote
            endpoint's jitter buffer always has a safety margin.  Set to 0
            for strict wall-clock pacing (not recommended for RTP).
        pace_prebuffer: Keep the initial buffer locally and pace it just like
            later audio. Useful with a live source that produces chunks at
            wall-clock speed. Otherwise the entire buffer is sent in a burst.
    """

    def __init__(
        self,
        send_fn: Callable[[bytes], Awaitable[None]],
        sample_rate: int,
        channels: int = 1,
        sample_width: int = 2,
        prebuffer_ms: float = 80,
        jitter_headroom_ms: float = 60,
        fill_with_silence_when_idle: bool = False,
        pace_prebuffer: bool = False,
    ) -> None:
        self._send_fn = send_fn
        self._sample_rate = sample_rate
        self._channels = channels
        self._sample_width = sample_width
        self._prebuffer_bytes = int(sample_rate * channels * sample_width * prebuffer_ms / 1000)
        self._pace_prebuffer = pace_prebuffer
        self._bytes_per_second = sample_rate * channels * sample_width
        # 20 ms frame — the smallest chunk we pace individually
        self._frame_bytes = int(sample_rate * channels * sample_width * 0.02)
        # Jitter buffer headroom — audio stays this far ahead of wall-clock
        self._jitter_headroom = jitter_headroom_ms / 1000
        # When set, on underrun the pacer emits a 20 ms PCM silence frame
        # instead of stalling. Keeps the RTP stream continuous for receivers
        # without PLC (notably PSTN via SIP trunks).
        self._fill_with_silence_when_idle = fill_with_silence_when_idle
        self._silence_frame = b"\x00" * self._frame_bytes

        self._queue: asyncio.Queue[bytes | str | _ResponseEnd] = asyncio.Queue()
        self._playback_failed = False
        self._last_boundary: asyncio.Future[bool] | None = None
        self._pending_boundaries: set[asyncio.Future[bool]] = set()
        self._interrupt_event = asyncio.Event()
        self._response_done = asyncio.Event()
        self._response_done.set()  # No response in flight initially
        self._task: asyncio.Task[None] | None = None
        self._playback_observer: Callable[[bytes, bool], None] | None = None
        self._drain_observer: Callable[[], Awaitable[None]] | None = None

    def _set_playback_observer(
        self,
        on_audio: Callable[[bytes, bool], None],
        on_drain: Callable[[], Awaitable[None]],
    ) -> None:
        """Let a transport report sent packets and finish its playback tail."""
        self._playback_observer = on_audio
        self._drain_observer = on_drain

    async def _send_audio(self, data: bytes, *, silence: bool = False) -> None:
        try:
            await self._send_fn(data)
        except Exception:
            self._playback_failed = True
            raise
        if self._playback_observer is not None:
            try:
                self._playback_observer(data, silence)
            except Exception:
                logger.exception("Error reporting paced playback")

    async def _finish_response(self, boundary: _ResponseEnd) -> None:
        drained = not self._playback_failed
        if self._drain_observer is not None:
            try:
                await self._drain_observer()
            except Exception:
                drained = False
                logger.exception("Error draining transport playback")
        if boundary.done is not None and not boundary.done.done():
            boundary.done.set_result(drained)
            self._pending_boundaries.discard(boundary.done)
        self._playback_failed = False
        # A later response may have arrived while the transport drained.
        # Its push() cleared this event; the previous boundary cannot set it.
        if self._queue.empty():
            self._response_done.set()

    async def _emit_silence_frame(self) -> None:
        """Send one 20 ms PCM silence frame, swallowing send errors.

        Used by the idle/underrun silence-fill paths when
        ``fill_with_silence_when_idle`` is set.  A send failure here
        indicates a transport-level problem that will surface again on
        the next real audio frame; we don't want to abort the pacer.
        """
        try:
            await self._send_audio(self._silence_frame, silence=True)
        except Exception:
            logger.exception("Error sending silence fill frame")

    def push(self, audio: bytes) -> None:
        """Enqueue audio (non-blocking). Called from provider callback."""
        if audio:
            self._response_done.clear()
            self._queue.put_nowait(audio)

    def end_of_response(self) -> None:
        """Signal end of AI response. Resets pacing for next response."""
        self._response_done.clear()
        done = asyncio.get_running_loop().create_future()
        self._last_boundary = done
        self._pending_boundaries.add(done)
        self._queue.put_nowait(_ResponseEnd(done))

    async def wait_for_response_done(self) -> None:
        """Wait until the current response has been fully flushed."""
        await self._response_done.wait()

    async def wait_for_response_boundary(self) -> bool:
        """Wait for the latest EOR's playback, independent of following silence.

        Follow newer EORs created while waiting. False means playback was
        interrupted, stopped or failed; a timeout must not cancel shared state.
        Without an EOR, wait for the outbound queue to finish its response.
        """
        while (boundary := self._last_boundary) is not None:
            drained = await asyncio.shield(boundary)
            if boundary is self._last_boundary:
                return drained
        await self.wait_for_response_done()
        return True

    def _discard_boundaries(self) -> None:
        for boundary in self._pending_boundaries:
            if not boundary.done():
                boundary.set_result(False)
        self._pending_boundaries.clear()

    def interrupt(self) -> None:
        """Drain queue + wake sender. Called on speech_start for barge-in."""
        # Swap with a fresh queue to avoid busy-loop drain
        old_queue = self._queue
        self._queue = asyncio.Queue()
        # Drain the old queue to call task_done on pending items
        while not old_queue.empty():
            try:
                old_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        # Wake _run() if it is blocked on the old queue's get().
        # _RESPONSE_END causes _run() to loop back to the top where the
        # next self._queue.get() resolves to the new (swapped) queue.
        # Queue is unbounded (maxsize=0) so put_nowait() never raises QueueFull.
        # _interrupt_event.set() below is the primary wakeup and handles the
        # race where _run() has already switched to self._queue.
        old_queue.put_nowait(_ResponseEnd())
        self._discard_boundaries()
        self._interrupt_event.set()
        self._response_done.set()  # Unblock any wait_for_response_done() waiters

    async def start(self) -> None:
        """Start the background sender task."""
        self._task = asyncio.get_running_loop().create_task(
            self._run(), name="outbound_audio_pacer"
        )

    async def stop(self) -> None:
        """Signal shutdown, await task with timeout, cancel if needed."""
        task = self._task
        if task is None:
            return
        self._queue.put_nowait(_STOP)
        try:
            # asyncio.wait, not wait_for: a cancellation of the caller must
            # propagate, not read as the sender's own and be swallowed.
            await asyncio.wait({task}, timeout=_STOP_GRACE_S)
        except asyncio.CancelledError:
            # The caller's own: the sender still ends first
            await cancel_and_wait(task, log_errors_to=logger)
            raise
        else:
            # Past the grace period the sender is cancelled; its own error raises
            await cancel_and_wait(task)
        finally:
            self._task = None
            self._discard_boundaries()

    # -- Internal sender loop --

    async def _interruptible_sleep(self, seconds: float) -> bool:
        """Sleep for *seconds*, returning True if interrupted.

        Uses ``asyncio.sleep()`` (single ``call_later``) instead of
        ``asyncio.wait_for(event.wait(), timeout)`` which creates and
        cancels a Task per call — ~10× lighter at 50 frames/sec.

        Interrupt is detected after waking, so worst-case latency is
        one sleep duration (~20 ms for frame pacing).
        """
        await asyncio.sleep(seconds)
        return self._interrupt_event.is_set()

    async def _send_paced(
        self,
        data: bytes,
        pace_start: float,
        cumulative: float,
    ) -> tuple[float, bool]:
        """Send *data* in frame-sized chunks with wall-clock pacing.

        Maintains ``_jitter_headroom`` seconds of lead over wall-clock so
        the remote jitter buffer always has a safety margin.

        Returns ``(updated_cumulative, interrupted)``.
        """
        headroom = self._jitter_headroom
        offset = 0
        while offset < len(data):
            if self._interrupt_event.is_set():
                return cumulative, True
            end = min(offset + self._frame_bytes, len(data))
            chunk = data[offset:end]
            offset = end
            try:
                await self._send_audio(chunk)
            except Exception:
                logger.exception("Error sending paced audio chunk")
                continue
            cumulative += len(chunk) / self._bytes_per_second
            ahead = cumulative - (time.monotonic() - pace_start)
            sleep_time = ahead - headroom
            if sleep_time > 0.002 and await self._interruptible_sleep(sleep_time):
                return cumulative, True
        return cumulative, False

    async def _run(self) -> None:
        """Background task: pre-buffer → burst → pace to wall-clock."""
        while True:
            try:
                if self._fill_with_silence_when_idle:
                    # Between responses, poll the queue on a 20 ms cadence
                    # and emit silence on timeout so the RTP stream stays
                    # continuous for receivers without PLC (e.g. SIP/PSTN).
                    try:
                        item = await asyncio.wait_for(self._queue.get(), timeout=0.02)
                    except TimeoutError:
                        await self._emit_silence_frame()
                        continue
                else:
                    item = await self._queue.get()
            except asyncio.CancelledError:
                return

            if item == _STOP:
                return

            if isinstance(item, _ResponseEnd):
                # Nothing to flush — channel handles resampler flush
                await self._finish_response(item)
                continue

            # Clear interrupt flag at the start of each new audio burst
            self._interrupt_event.clear()

            audio: bytes = item  # ty: ignore[invalid-assignment]

            # --- Pre-buffer phase: accumulate ~prebuffer_ms before first send ---
            buf = bytearray(audio)
            next_item: bytes | str | _ResponseEnd | None = None
            interrupted = False
            # Live sources may deliver 100 ms packets just over 100 ms apart.
            # Bound the total wait by the requested local buffer duration.
            deadline = time.monotonic() + self._prebuffer_bytes / self._bytes_per_second

            while len(buf) < self._prebuffer_bytes:
                if self._interrupt_event.is_set():
                    interrupted = True
                    break
                wait = deadline - time.monotonic() if self._pace_prebuffer else 0.1
                if wait <= 0:
                    break
                try:
                    next_item = await asyncio.wait_for(self._queue.get(), timeout=wait)
                except TimeoutError:
                    break
                if isinstance(next_item, str | _ResponseEnd):
                    if next_item == _STOP:
                        # Send what we have, then exit
                        if buf:
                            with contextlib.suppress(Exception):
                                await self._send_audio(bytes(buf))
                        return
                    if isinstance(next_item, _ResponseEnd):
                        break
                else:
                    if next_item:
                        buf.extend(next_item)

            # If interrupted during pre-buffer, discard and wait for next response
            if interrupted or self._interrupt_event.is_set():
                self._interrupt_event.clear()
                continue

            # --- Send the pre-buffer burst (capped) then pace the overflow ---
            burst_end = 0 if self._pace_prebuffer else min(len(buf), self._prebuffer_bytes)
            burst = bytes(buf[:burst_end])
            overflow = bytes(buf[burst_end:])

            if burst:
                try:
                    await self._send_audio(burst)
                except Exception:
                    logger.exception("Error sending pre-buffered audio")
                    if isinstance(next_item, _ResponseEnd):
                        await self._finish_response(next_item)
                    continue

            burst_ms = len(burst) * 1000 / self._bytes_per_second
            overflow_ms = len(overflow) * 1000 / self._bytes_per_second
            logger.debug(
                "Pacer: prebuffer burst=%.0fms, overflow=%.0fms",
                burst_ms,
                overflow_ms,
            )

            # Start wall-clock pacing from after the burst
            pace_start = time.monotonic()
            cumulative = len(burst) / self._bytes_per_second

            # Pace any overflow from the pre-buffer (large initial chunk)
            if overflow:
                cumulative, was_interrupted = await self._send_paced(
                    overflow, pace_start, cumulative
                )
                if was_interrupted:
                    self._interrupt_event.clear()
                    continue

            # Even a short reply ending during prefill needs paced playback.
            if isinstance(next_item, _ResponseEnd):
                await self._finish_response(next_item)
                continue

            # --- Paced sending phase: process queue items ---
            underruns = 0
            max_behind_ms = 0.0
            while True:
                # Check how far ahead of wall-clock we are
                ahead = cumulative - (time.monotonic() - pace_start)
                if -ahead * 1000 > max_behind_ms:
                    max_behind_ms = -ahead * 1000
                # Wait for the next chunk with a timeout slightly beyond
                # our lead time.  If the queue runs dry, that's an underrun.
                # When silence-fill is enabled we cap the timeout at 20 ms
                # so intra-response stalls are filled on the same cadence
                # as the outer loop's inter-response fill — otherwise the
                # first underrun still has a ~100 ms hole.
                wait_timeout = 0.02 if self._fill_with_silence_when_idle else max(ahead + 0.1, 0.1)
                try:
                    next_item = await asyncio.wait_for(self._queue.get(), timeout=wait_timeout)
                except asyncio.CancelledError:
                    return
                except TimeoutError:
                    # Queue ran dry.  Only count it as a real underrun if
                    # we've actually fallen behind wall-clock; being ahead
                    # (jitter_headroom) and just polling empty is normal
                    # silence-fill behavior and shouldn't log as an error.
                    behind = -(cumulative - (time.monotonic() - pace_start))
                    if behind > 0:
                        underruns += 1
                        if underruns <= 5:
                            logger.warning(
                                "Pacer underrun #%d: queue empty, %.0fms behind",
                                underruns,
                                behind * 1000,
                            )
                        if self._fill_with_silence_when_idle:
                            # Truly out of runway: emit a 20 ms silence frame
                            # to keep the RTP stream continuous, and advance
                            # the pacing clock so we don't try to catch up on
                            # the next real audio. While still ahead (jitter
                            # headroom) we just keep polling instead — filling
                            # early splices silence into the middle of the
                            # response, which listeners hear as chopped speech
                            # whenever the provider delivers in bursts.
                            await self._emit_silence_frame()
                            cumulative += 0.02
                    continue

                if isinstance(next_item, str | _ResponseEnd):
                    if next_item == _STOP:
                        return
                    if isinstance(next_item, _ResponseEnd):
                        if underruns or max_behind_ms > 20:
                            logger.info(
                                "Pacer: response done, underruns=%d max_behind=%.0fms",
                                underruns,
                                max_behind_ms,
                            )
                        await self._finish_response(next_item)
                        break  # back to outer loop for next response
                    continue

                # Check interrupt before sending
                if self._interrupt_event.is_set():
                    self._interrupt_event.clear()
                    break  # back to outer loop

                assert isinstance(next_item, bytes)
                audio = next_item
                if not audio:
                    continue

                # Pace large items frame-by-frame, small items in one shot
                if self._pace_prebuffer or len(audio) > self._frame_bytes * 2:
                    cumulative, was_interrupted = await self._send_paced(
                        audio, pace_start, cumulative
                    )
                    if was_interrupted:
                        self._interrupt_event.clear()
                        break
                else:
                    try:
                        await self._send_audio(audio)
                    except Exception:
                        logger.exception("Error sending paced audio")
                        continue

                    # Wall-clock pacing
                    chunk_s = len(audio) / self._bytes_per_second
                    cumulative += chunk_s
                    ahead = cumulative - (time.monotonic() - pace_start)
                    sleep_time = ahead - self._jitter_headroom
                    if sleep_time > 0.002 and await self._interruptible_sleep(sleep_time):
                        self._interrupt_event.clear()
                        break  # back to outer loop
