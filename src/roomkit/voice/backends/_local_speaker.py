"""The local speaker as one persistent output stream (RFC §12.3.4).

:class:`~roomkit.voice.backends.local.LocalAudioBackend` plays every response,
realtime or streamed TTS, through one PortAudio output stream opened once and
kept open: its thread pulls queued PCM block by block and plays silence when
there is none. An output stream opened per response starts at a new render-to-capture
delay each time, which the audio server then takes seconds to settle — an echo
canceller cannot follow a delay moving under it (measured on PipeWire: a quarter
of the echo left above -50 dBFS, against one twentieth with the delay held
still).

The speaker knows nothing of sessions or echo cancellation. It tells the backend
what it gives the device, with the time it will play, and once the device took a
block it hands over a :class:`SpeakerBlock` saying what was played.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from roomkit.voice.backends._speaker_stream import KEPT_S, SpeakerStream

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger("roomkit.voice.local")

MAX_BUFFER_SECONDS = 30
_MAX_UNDERRUN_WARNINGS = 5


@dataclass(frozen=True, slots=True)
class SpeakerBlock:
    """One block the speaker played.

    Attributes:
        data: The whole block: the queued audio and the silence completing it.
        written: Bytes of queued audio in the block (0: silence only, or what a
            cut came too late to stop).
        drained: The response's last audio was in this block, or a response that
            had no audio completed.
        flushed: The queue was flushed (a cut) since the previous block.
        queued: Audio is still to be played after this block.
    """

    data: bytes
    written: int
    drained: bool
    flushed: bool
    queued: bool


@dataclass(slots=True)
class _Filled:
    """A block on its way: filled from the queue, not yet all taken by the device."""

    data: bytearray
    written: int
    drained: bool
    ends: int
    """The stream's frame that follows the block."""


class LocalSpeaker:
    """A persistent output stream fed from a byte queue.

    Playback is primed: the speaker holds silence until ``prebuffer_ms`` of audio
    is queued, so the burst jitter of a realtime provider or a streamed TTS does
    not scatter gaps through a sentence. Priming is released early when the
    response is complete (short responses) or after ~100 ms without new audio,
    and re-armed on every underrun, so a starvation makes one re-prime.

    Args:
        sd: The ``sounddevice`` module.
        sample_rate: Playback sample rate (Hz).
        channels: Number of channels.
        block_duration_ms: Duration of each output block.
        device: Output device index or name (None = default).
        latency_ms: Audio kept in PortAudio's buffer, in milliseconds, when more
            than ``KEPT_S``.
        prebuffer_ms: Audio to accumulate before playing (``0``: the first byte).
        on_block: Called on the speaker's thread once the device took a block.
        on_written: Called on the speaker's thread with each piece given to the
            device and the ``time.monotonic()`` at which it takes it.
        on_finished: Called once when the stream stops, with whether this
            speaker stopped it (on the thread that closed it) or not (False: the
            device went away, on an audio thread).
    """

    def __init__(
        self,
        sd: Any,
        *,
        sample_rate: int,
        channels: int,
        block_duration_ms: int,
        device: int | str | None,
        prebuffer_ms: int,
        on_block: Callable[[SpeakerBlock], None],
        on_written: Callable[[bytes, float], None],
        on_finished: Callable[[bool], None] | None = None,
        latency_ms: float | None = None,
    ) -> None:
        self._sd = sd
        self._sample_rate = sample_rate
        self._channels = channels
        self._blocksize = int(sample_rate * block_duration_ms / 1000)
        self._device = device
        self._kept_s = max(KEPT_S, (latency_ms or 0) / 1000)
        self._frame_width = channels * 2  # int16
        self._on_block = on_block
        self._on_written = on_written
        self._on_finished = on_finished

        self._stream: SpeakerStream | None = None
        # Which stream is current: a finished callback of a replaced stream,
        # late from PortAudio's thread, must not mark the new one finished.
        self._generation = 0
        self._finished = False
        self._closing = False

        self._lock = threading.Lock()
        self._queue: deque[bytes] = deque()
        self._offset = 0  # bytes consumed in the front chunk
        # Running total of queued bytes: an O(1) check for each block.
        self._buffered = 0
        self._max_bytes = sample_rate * self._frame_width * MAX_BUFFER_SECONDS
        self._prebuffer_bytes = int(sample_rate * self._frame_width * prebuffer_ms / 1000)
        self._priming = True
        # Set by end_response(): drains a final buffer smaller than the prebuffer.
        self._response_complete = False
        # Missing end-of-response valve: after ~100 ms of priming with no new
        # audio, drain whatever is queued (the SIP pacer's accumulate timeout).
        self._prime_idle_blocks = 0
        self._prime_max_idle_blocks = max(1, 100 // block_duration_ms)
        # Set by flush(): silence until the next append, which a provider still
        # streaming the cut response must not refill.
        self._interrupted = False
        self._flushed = False
        self._underruns = 0
        # What the device has not taken yet: the last block may be given to it in
        # pieces, the first ``_given`` bytes so far.
        self._filled: deque[_Filled] = deque()
        self._given = 0
        self._ends = 0  # frames filled since the stream opened

    # -- lifecycle -------------------------------------------------------------

    @property
    def is_open(self) -> bool:
        """Whether the stream is open and still running."""
        return self._stream is not None and not self._finished

    def open(self) -> None:
        """Open and start the stream; a no-op while it runs.

        A new stream starts from a clean queue, so a second caller while
        another response plays never clobbers the live buffer.
        """
        if self.is_open:
            return
        self._discard_stream()
        self._reset_queue(interrupted=False)
        with self._lock:
            self._filled.clear()
            self._ends = 0
        self._generation += 1
        generation = self._generation
        self._finished = False
        self._closing = False
        stream = SpeakerStream(
            self._sd,
            sample_rate=self._sample_rate,
            channels=self._channels,
            device=self._device,
            kept_s=self._kept_s,
            take=self._take,
            on_written=self._on_written,
            on_taken=self._report,
            on_failed=lambda: self._stream_finished(generation),
        )
        stream.start()
        self._stream = stream
        logger.info(
            "Speaker stream: rate=%dHz blocksize=%d buffer=%dms device=%s",
            self._sample_rate,
            self._blocksize,
            round(self._kept_s * 1000),
            self._device if self._device is not None else "default",
        )

    def close(self) -> None:
        """Stop the stream and drop the queued audio."""
        self._reset_queue(interrupted=self._interrupted)
        self._closing = True
        self._discard_stream()

    def _discard_stream(self) -> None:
        stream, self._stream = self._stream, None
        if stream is None:
            return
        try:
            stream.stop()
        except Exception:
            logger.debug("Error closing the speaker stream", exc_info=True)
        # PortAudio's ALSA host never calls a blocking stream's finished callback.
        self._stream_finished(self._generation)

    def _stream_finished(self, generation: int) -> None:
        """Say the stream stopped, once: PortAudio's callback (CoreAudio, WASAPI),
        the speaker's thread and closing may each report it."""
        with self._lock:
            if generation != self._generation or self._finished:
                return
            self._finished = True
        if self._on_finished is not None:
            self._on_finished(self._closing)

    @property
    def latency(self) -> float:
        """Seconds between the device taking a block and playing it."""
        if self._stream is None:
            return 0.0
        try:
            return self._stream.latency
        except Exception:
            return 0.0

    # -- the queue -------------------------------------------------------------

    @property
    def underruns(self) -> int:
        """Mid-response starvations: the queue ran dry before the response ended."""
        return self._underruns

    @property
    def buffered_bytes(self) -> int:
        return self._buffered

    @property
    def max_bytes(self) -> int:
        """The queue's bound: 30 s of audio."""
        return self._max_bytes

    def append(self, data: bytes) -> tuple[int, bool]:
        """Queue as much of *data* as the bound allows.

        Returns the bytes queued, and whether this ended a cut's silence.
        """
        with self._lock:
            resumed = self._interrupted
            self._interrupted = False
            available = max(0, self._max_bytes - self._buffered)
            available -= available % self._frame_width
            accepted = data[:available]
            if accepted:
                self._queue.append(accepted)
                self._buffered += len(accepted)
            # New audio means a response is in flight: a stale end-of-response
            # must not release the priming gate early.
            self._response_complete = False
            self._prime_idle_blocks = 0
        return len(accepted), resumed

    def begin_response(self) -> None:
        """A new response starts: a previous cut no longer silences the speaker."""
        with self._lock:
            self._interrupted = False
            self._response_complete = False

    def end_response(self) -> None:
        """The response is complete: release a partial prebuffer.

        Ignored after a cut: providers end a response on barge-in too (e.g.
        Gemini's ``interrupted``), and that stale signal must not release the
        priming gate for the next one.
        """
        with self._lock:
            if not self._interrupted:
                self._response_complete = True

    def flush(self) -> int:
        """Drop the queued audio and play silence until the next append.

        What PortAudio's buffer holds still plays, ``KEPT_S`` at most: it is the
        reference of an echo, but no longer counts as the response's audio.

        Returns the number of chunks dropped. The next block reports
        ``flushed``.
        """
        with self._lock:
            queued = len(self._queue)
            if self._filled:
                last = self._filled[-1].data
                last[self._given :] = bytes(len(last) - self._given)
            for block in self._filled:
                block.written = 0
                block.drained = False
            self._reset_queue_locked(interrupted=True)
            self._flushed = True
        return queued

    def _reset_queue(self, *, interrupted: bool) -> None:
        with self._lock:
            self._reset_queue_locked(interrupted=interrupted)

    def _reset_queue_locked(self, *, interrupted: bool) -> None:
        self._queue.clear()
        self._offset = 0
        self._buffered = 0
        self._priming = True
        self._response_complete = False
        self._prime_idle_blocks = 0
        self._interrupted = interrupted

    # -- the speaker's thread --------------------------------------------------

    def _take(self, frames: int) -> bytes:
        """The next *frames* to give the device, filling blocks as needed."""
        needed = frames * self._frame_width
        taken = bytearray()
        starved = 0
        with self._lock:
            while len(taken) < needed:
                if not self._filled or self._given == len(self._filled[-1].data):
                    starved = self._fill_block() or starved
                data = self._filled[-1].data
                piece = data[self._given : self._given + needed - len(taken)]
                self._given += len(piece)
                taken += piece
        if starved and starved <= _MAX_UNDERRUN_WARNINGS:
            logger.warning(
                "Speaker underrun #%d — buffer starved mid-response, re-priming", starved
            )
        return bytes(taken)

    def _fill_block(self) -> int:
        """Fill one more block from the queue, silence for the rest (lock held).
        Returns the underrun's number when the queue starved, else 0."""
        data = bytearray(self._blocksize * self._frame_width)
        written, drained, starved = self._fill(data, len(data))
        self._ends += self._blocksize
        self._filled.append(_Filled(data, written, drained, self._ends))
        self._given = 0
        return starved

    def _report(self, taken: int) -> None:
        """Hand over the blocks of which the device took the last frame."""
        while True:
            with self._lock:
                if not self._filled or self._filled[0].ends > taken:
                    return
                block = self._filled.popleft()
                flushed, self._flushed = self._flushed, False
                queued = bool(self._queue) or any(b.written for b in self._filled)
            self._on_block(
                SpeakerBlock(bytes(block.data), block.written, block.drained, flushed, queued)
            )

    def _fill(self, outdata: Any, needed: int) -> tuple[int, bool, int]:
        """Copy queued audio into *outdata* (lock held).

        Returns the bytes written, whether the response drained, and the
        underrun's number when the queue starved mid-response (else 0).
        """
        drained = False
        # After a cut, never drain. While priming, hold silence until enough
        # audio is queued; both fall through so the block is still reported.
        draining = not self._interrupted
        if draining and self._priming:
            if self._response_complete and self._buffered == 0:
                # A response with no audio still ends.
                self._response_complete = False
                drained = True
            release = (
                self._buffered >= max(self._prebuffer_bytes, 1)
                or (self._response_complete and self._buffered > 0)
                or (self._buffered > 0 and self._prime_idle_blocks >= self._prime_max_idle_blocks)
            )
            if release:
                # Drain starts in this same block — none is wasted.
                self._priming = False
                self._prime_idle_blocks = 0
            else:
                self._prime_idle_blocks += 1
                draining = False
        if not draining:
            return 0, drained, 0

        written = 0
        while written < needed and self._queue:
            chunk = self._queue[0]
            n = min(len(chunk) - self._offset, needed - written)
            outdata[written : written + n] = chunk[self._offset : self._offset + n]
            written += n
            self._offset += n
            if self._offset >= len(chunk):
                self._queue.popleft()
                self._offset = 0
        self._buffered -= written
        if written == needed:
            return written, drained, 0

        # The queue ran dry mid-block: re-arm the prebuffer. A complete response
        # ends here; anything else is a starvation, counted.
        self._priming = True
        self._prime_idle_blocks = 0
        if self._response_complete:
            self._response_complete = False
            return written, True, 0
        self._underruns += 1
        return written, drained, self._underruns
