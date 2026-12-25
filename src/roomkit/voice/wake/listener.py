"""Wait for a wake phrase on a shared source, then name where its audio begins (RFC §12.12)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import queue
import threading
from collections import deque
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any
from uuid import uuid4

if TYPE_CHECKING:
    from roomkit.voice.audio_frame import AudioFrame
    from roomkit.voice.capture import AudioCaptureSource, CaptureMark, CaptureSubscription
    from roomkit.voice.wake.base import WakeWordDetection, WakeWordDetector

logger = logging.getLogger("roomkit.voice.wake")

# A source closed by its owner sends nothing more. Look for it at this interval.
_CLOSED_CHECK_SECONDS = 1.0


@dataclass(frozen=True)
class WakeWord:
    """A wake phrase, and the position from which a session replays it."""

    phrase: str
    """The configured phrase that was heard."""

    mark: CaptureMark
    """Position just before the phrase in the source's backlog."""

    confidence: float | None = None
    """Detector confidence, from 0 to 1, when measured."""

    def session_metadata(self) -> dict[str, Any]:
        """Session metadata that makes a capture-aware transport replay from the phrase."""
        return {"capture_since": self.mark}


class WakeWordListener:
    """Run a detector on a shared capture source between conversations.

    The detector is attached during :meth:`listen` alone: a source's frames
    precede echo cancellation, so it would otherwise hear the assistant. The
    application starts and stops the source.

    Example::

        from roomkit_providers.local_audio import LocalMicSource

        mic = LocalMicSource()
        mic.start()
        listener = WakeWordListener(mic, detector)
        while True:
            wake = await listener.listen()
            session = await channel.start_session(
                "room", "me", connection=None, metadata=wake.session_metadata()
            )
            ...  # until the session ends

    Args:
        source: The microphone, shared with the session's transport.
        detector: What recognizes the phrase.
        pre_roll_ms: Audio kept before the start of the phrase.
        name: Diagnostic label of the capture subscription.
    """

    def __init__(
        self,
        source: AudioCaptureSource,
        detector: WakeWordDetector,
        *,
        pre_roll_ms: int = 500,
        name: str = "wake-word",
    ) -> None:
        if pre_roll_ms < 0:
            raise ValueError("pre_roll_ms must not be negative")
        self._source = source
        self._detector = detector
        self._pre_roll_ms = pre_roll_ms
        self._name = name

    async def listen(self) -> WakeWord:
        """Wait for a phrase in the audio captured from now on.

        The detector is detached when this returns, and when it is cancelled.
        Call it again after the conversation to listen with fresh state.
        Meanwhile, what the first voice session of the process would compile
        before it connects (about a second) is compiled in a thread.

        Raises:
            RuntimeError: The source was closed.
            Exception: What the detector raised, if it failed.
        """
        # Imported here: the channels import roomkit.voice.
        from roomkit.channels._mark_copies import compile_mark_patterns

        wait = _Wait(self._source, self._detector, self._pre_roll_ms, self._name)
        warming = asyncio.create_task(compile_mark_patterns(), name="roomkit-wake-warm")
        try:
            return await wait.heard
        finally:
            wait.stop()
            warming.cancel()  # a compilation begun goes on in its thread


class _Wait:
    """One call of ``listen()``: the capture thread queues, a thread detects."""

    def __init__(
        self,
        source: AudioCaptureSource,
        detector: WakeWordDetector,
        pre_roll_ms: int,
        name: str,
    ) -> None:
        self._loop = asyncio.get_running_loop()
        self.heard: asyncio.Future[WakeWord] = self._loop.create_future()
        self._detector = detector
        self._stream = f"{name}:{uuid4()}"
        self._pre_roll_ms = pre_roll_ms
        self._first = self._next = source.mark()
        # Room for the whole backlog: audio older than that cannot be replayed.
        blocks = int(source.backlog_seconds * 1000 / source.block_duration_ms)
        self._frames: queue.Queue[tuple[CaptureMark, AudioFrame] | None] = queue.Queue(
            max(16, blocks)
        )
        self._history: deque[tuple[CaptureMark, float]] = deque(maxlen=max(16, blocks))
        self._stopped = threading.Event()
        # A replay from the mark delivers each later frame once and in order, so
        # counting the calls gives the position of each frame.
        self._subscription: CaptureSubscription = source.subscribe(
            self._capture, since=self._first, name=name
        )
        threading.Thread(target=self._run, name=f"roomkit-{name}", daemon=True).start()

    def stop(self) -> None:
        self._stopped.set()
        self._subscription.unsubscribe()
        with contextlib.suppress(queue.Full):
            self._frames.put_nowait(None)  # ends the thread's wait at once

    def _capture(self, frame: AudioFrame) -> None:
        position, self._next = self._next, replace(self._next, sequence=self._next.sequence + 1)
        try:
            self._frames.put_nowait((position, frame))
        except queue.Full:
            logger.debug("The wake word detector is behind; a frame was skipped")

    def _run(self) -> None:
        try:
            wake = self._detect()
        except Exception as exc:
            self._settle(exc)
        else:
            if wake is not None:
                self._settle(wake)
        finally:
            self._detector.reset(self._stream)

    def _detect(self) -> WakeWord | None:
        while not self._stopped.is_set():
            try:
                captured = self._frames.get(timeout=_CLOSED_CHECK_SECONDS)
            except queue.Empty:
                if self._subscription.active or self._stopped.is_set():
                    continue
                raise RuntimeError("the capture source was closed") from None
            if captured is None:
                return None
            position, frame = captured
            self._history.append((position, _duration_ms(frame)))
            if detection := self._detector.process(frame, self._stream):
                return self._wake(detection)
        return None

    def _wake(self, detection: WakeWordDetection) -> WakeWord:
        """Back from the last frame, to the one that begins before the phrase."""
        wanted = detection.elapsed_ms + self._pre_roll_ms
        mark = self._first
        for position, duration in reversed(self._history):
            mark = position
            wanted -= duration
            if wanted <= 0:
                break
        return WakeWord(phrase=detection.phrase, mark=mark, confidence=detection.confidence)

    def _settle(self, outcome: WakeWord | Exception) -> None:
        def settle() -> None:
            if self.heard.done():
                return
            if isinstance(outcome, WakeWord):
                self.heard.set_result(outcome)
            else:
                self.heard.set_exception(outcome)

        with contextlib.suppress(RuntimeError):  # the loop closed meanwhile
            self._loop.call_soon_threadsafe(settle)


def _duration_ms(frame: AudioFrame) -> float:
    second = frame.sample_rate * frame.channels * frame.sample_width
    return len(frame.data) * 1000 / second
