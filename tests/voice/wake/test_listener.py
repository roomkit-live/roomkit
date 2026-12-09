"""WakeWordListener: wait for a phrase on a shared source, replay it into a session."""

from __future__ import annotations

import asyncio

import pytest

from roomkit.voice import AudioFrame
from roomkit.voice.capture import MockCaptureSource
from roomkit.voice.wake import WakeWord, WakeWordDetection, WakeWordDetector, WakeWordListener


class Scripted(WakeWordDetector):
    """Hears its phrase in a block filled with ``trigger``, begun ``elapsed_ms`` earlier."""

    def __init__(self, trigger: int, elapsed_ms: float = 0.0, failure: bool = False) -> None:
        self.trigger = trigger
        self.elapsed_ms = elapsed_ms
        self.failure = failure
        self.heard: list[tuple[str, int]] = []
        self.released: list[str] = []

    @property
    def name(self) -> str:
        return "Scripted"

    def process(self, frame: AudioFrame, stream: str) -> WakeWordDetection | None:
        if self.failure:
            raise ValueError("broken model")
        self.heard.append((stream, frame.data[0]))
        if frame.data[0] != self.trigger:
            return None
        return WakeWordDetection("salut marcel", self.elapsed_ms, confidence=0.9)

    def reset(self, stream: str) -> None:
        self.released.append(stream)


def feed(mic: MockCaptureSource, first: int, last: int) -> None:
    for fill in range(first, last + 1):
        mic.feed(bytes([fill]) * mic.block_bytes)


def replay(mic: MockCaptureSource, wake: WakeWord) -> list[int]:
    """First byte of each block a session gets when it opens with this wake word."""
    seen: list[int] = []
    subscription = mic.subscribe(
        lambda frame: seen.append(frame.data[0]), since=wake.session_metadata()["capture_since"]
    )
    assert not subscription.truncated
    subscription.unsubscribe()
    return seen


async def armed(listener: WakeWordListener) -> asyncio.Task[WakeWord]:
    """Start a wait and let it attach before the test feeds any audio."""
    wait = asyncio.create_task(listener.listen())
    await asyncio.sleep(0)
    return wait


async def until(condition) -> None:
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.001)


async def test_a_session_replays_the_phrase_and_the_request_that_follows_it():
    mic, detector = MockCaptureSource(), Scripted(trigger=20, elapsed_ms=100)
    wait = await armed(WakeWordListener(mic, detector, pre_roll_ms=40))
    feed(mic, 1, 20)
    wake = await wait
    assert (wake.phrase, wake.confidence) == ("salut marcel", 0.9)
    feed(mic, 21, 25)  # spoken while the session is being opened
    # Five blocks of phrase and two of pre-roll end with block 20.
    assert replay(mic, wake) == list(range(14, 26))


async def test_the_detector_hears_nothing_between_two_waits():
    mic, detector = MockCaptureSource(), Scripted(trigger=3)
    listener = WakeWordListener(mic, detector, pre_roll_ms=0)
    for _ in range(2):
        wait = await armed(listener)
        feed(mic, 1, 3)
        await wait
        feed(mic, 50, 60)
    assert [block for _, block in detector.heard] == [1, 2, 3, 1, 2, 3]
    # Each wait has a stream of its own, released at its end.
    streams = list(dict.fromkeys(stream for stream, _ in detector.heard))
    assert len(streams) == 2
    await until(lambda: detector.released == streams)


async def test_a_mark_never_reaches_into_the_previous_conversation():
    mic, detector = MockCaptureSource(), Scripted(trigger=2, elapsed_ms=500)
    feed(mic, 100, 120)
    wait = await armed(WakeWordListener(mic, detector))
    feed(mic, 1, 2)
    assert replay(mic, await wait) == [1, 2]


async def test_cancelling_the_wait_detaches_the_detector():
    mic, detector = MockCaptureSource(), Scripted(trigger=99)
    wait = await armed(WakeWordListener(mic, detector))
    wait.cancel()
    with pytest.raises(asyncio.CancelledError):
        await wait
    await until(lambda: len(detector.released) == 1)
    feed(mic, 1, 5)
    assert detector.heard == []


async def test_a_detector_failure_ends_the_wait():
    mic = MockCaptureSource()
    wait = await armed(WakeWordListener(mic, Scripted(trigger=1, failure=True)))
    feed(mic, 1, 1)
    with pytest.raises(ValueError, match="broken model"):
        await wait


async def test_closing_the_source_ends_the_wait(monkeypatch):
    monkeypatch.setattr("roomkit.voice.wake.listener._CLOSED_CHECK_SECONDS", 0.01)
    mic = MockCaptureSource()
    wait = await armed(WakeWordListener(mic, Scripted(trigger=1)))
    mic.close()
    with pytest.raises(RuntimeError, match="the capture source was closed"):
        await wait


def test_the_pre_roll_cannot_be_negative():
    with pytest.raises(ValueError, match="pre_roll_ms"):
        WakeWordListener(MockCaptureSource(), Scripted(trigger=1), pre_roll_ms=-1)


async def test_the_first_session_of_the_process_is_prepared_while_it_waits(monkeypatch):
    compiled = asyncio.Event()

    async def compile_patterns() -> None:
        compiled.set()

    monkeypatch.setattr("roomkit.channels._mark_copies.compile_mark_patterns", compile_patterns)
    wait = await armed(WakeWordListener(MockCaptureSource(), Scripted(trigger=20)))
    await asyncio.wait_for(compiled.wait(), 5)
    assert not wait.done()
    wait.cancel()
