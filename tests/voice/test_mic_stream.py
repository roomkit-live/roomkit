"""The microphone read from PortAudio's buffer (RFC §12.3.4, §12.12)."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from roomkit.voice import _device_clock, _mic_stream
from roomkit.voice._device_clock import CAPTURED_AT
from roomkit.voice._mic_stream import MicStream
from roomkit.voice.audio_frame import AudioFrame
from tests.voice.backends.fake_audio_devices import FakeMic

BLOCK = 320
BLOCK_S = 0.02


def _mic(on_frame, device: type = FakeMic) -> MicStream:
    sd = SimpleNamespace(RawInputStream=device)
    return MicStream(
        sd, sample_rate=16000, channels=1, block_frames=BLOCK, device=None, on_frame=on_frame
    )


@pytest.fixture
def now(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The time, set by the test; blocks arrive as they end."""
    clock = [100.0]
    for module in (_device_clock, _mic_stream):
        monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    return clock


def _blocks(first: int, count: int = 1) -> bytes:
    return b"".join(bytes([first + n]) * BLOCK * 2 for n in range(count))


def test_what_was_captured_during_a_hold_is_all_delivered_and_dated(now: list[float]) -> None:
    frames: list[AudioFrame] = []
    mic = _mic(frames.append)
    mic.poll()
    for n in range(5):
        now[0] = 100 + (n + 1) * BLOCK_S
        mic._stream.held += _blocks(n)
        mic.poll()
    now[0] = 100 + 9 * BLOCK_S + 0.007  # Python held for four blocks
    mic._stream.held += _blocks(5, 4)
    mic.poll()

    assert b"".join(f.data for f in frames) == _blocks(0, 9)
    dates = [f.metadata[CAPTURED_AT] for f in frames]
    assert dates == pytest.approx([100 + n * BLOCK_S for n in range(9)])


def test_a_part_of_a_block_waits_for_the_rest(now: list[float]) -> None:
    frames: list[AudioFrame] = []
    mic = _mic(frames.append)
    mic._stream.held += _blocks(1)[:200]
    mic.poll()
    assert frames == []
    mic._stream.held += _blocks(1)[200:]
    mic.poll()
    assert [f.data for f in frames] == [_blocks(1)]


def test_what_follows_an_overflow_is_dated_after_the_loss(now: list[float]) -> None:
    frames: list[AudioFrame] = []
    mic = _mic(frames.append)
    mic.poll()
    now[0] = 100 + BLOCK_S
    mic._stream.held += _blocks(0)
    mic.poll()
    now[0] = 100 + 0.4  # the buffer kept two blocks, then was full
    mic._stream.held += _blocks(1, 2)
    mic._stream.overflowed = True
    mic.poll()
    mic.poll()
    now[0] = 100 + 0.42
    mic._stream.held += _blocks(3)
    mic.poll()
    dates = [f.metadata[CAPTURED_AT] for f in frames]
    assert dates == pytest.approx([100, 100.02, 100.04, 100.4])


def test_it_looks_again_when_the_next_block_is_due(now: list[float]) -> None:
    mic = _mic(lambda frame: None)
    mic.poll()
    now[0] = 100 + BLOCK_S
    mic._stream.held += _blocks(0)
    assert mic.poll() == pytest.approx(BLOCK_S - 0.002)
    now[0] += BLOCK_S + 0.005
    assert mic.poll() == pytest.approx(0.002)  # late: any moment now
    now[0] += 1
    assert mic.poll() == pytest.approx(BLOCK_S)  # gone: no busy loop


def test_stopping_a_microphone_that_went_silent_returns_at_once() -> None:
    """A blocking read would never return: PortAudio waits for audio for ever."""
    mic = _mic(lambda frame: None)
    mic.start()
    time.sleep(0.05)
    started = time.monotonic()
    mic.stop()
    assert time.monotonic() - started < 0.5
    assert not mic._thread.is_alive()
    assert mic._stream.calls == ["start", "abort", "close"]


def test_a_frame_handler_may_stop_the_microphone_itself() -> None:
    done = threading.Event()

    def stop(frame: AudioFrame) -> None:
        mic.stop()
        done.set()

    mic = _mic(stop)
    mic._stream.held += _blocks(0, 3)
    mic.start()
    assert done.wait(2)
    mic._thread.join(2)
    assert not mic._thread.is_alive()
    assert mic._stream.calls == ["start", "abort", "close"]


def test_a_handler_that_fails_costs_its_block_only(now: list[float]) -> None:
    frames: list[AudioFrame] = []

    def fail_once(frame: AudioFrame) -> None:
        frames.append(frame)
        if len(frames) == 1:
            raise RuntimeError("no")

    mic = _mic(fail_once)
    mic._stream.held += _blocks(0, 2)
    mic.poll()
    assert len(frames) == 2


def test_a_device_that_does_not_start_is_closed() -> None:
    class Refuses(FakeMic):
        def start(self) -> None:
            raise RuntimeError("device busy")

    mic = _mic(lambda frame: None, Refuses)
    with pytest.raises(RuntimeError, match="busy"):
        mic.start()
    assert mic._stream.calls == ["close"]
