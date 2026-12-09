"""The speaker fed through PortAudio's buffer, and what "played" means then."""

from __future__ import annotations

import logging
import threading
import time
from types import SimpleNamespace

import pytest

from roomkit.voice import _device_clock
from roomkit.voice.backends import _speaker_stream
from roomkit.voice.backends._local_speaker import LocalSpeaker, SpeakerBlock
from tests.voice.backends.fake_audio_devices import FakeSpeaker

RATE = 24000
BLOCK = 480
MS = RATE // 1000


class _Rig:
    """A speaker on a fake device, its thread replaced by the test."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, **kwargs) -> None:
        self.now = 100.0
        clock = SimpleNamespace(monotonic=lambda: self.now)
        for module in (_device_clock, _speaker_stream):
            monkeypatch.setattr(module, "time", clock)
        monkeypatch.setattr(_speaker_stream.SpeakerStream, "start", lambda stream: None)
        self.blocks: list[SpeakerBlock] = []
        self.written: list[tuple[float, bytes]] = []
        self.speaker = LocalSpeaker(
            SimpleNamespace(RawOutputStream=FakeSpeaker),
            sample_rate=RATE,
            channels=1,
            block_duration_ms=20,
            device=None,
            prebuffer_ms=0,
            on_block=self.blocks.append,
            on_written=lambda pcm, at: self.written.append((at, pcm)),
            **kwargs,
        )
        self.speaker.open()
        self.stream = self.speaker._stream
        self.device = self.stream._stream
        while self.stream._sized_at is None:  # it plays the silence it opened with
            self.run(2)
        self.run(10)

    def run(self, ms: int, *, held: bool = False) -> None:
        """Let the device play *ms*, with Python looking afterwards unless *held*."""
        self.now += ms / 1000
        self.device.play(ms * MS)
        if not held:
            self.stream.poll()

    def say(self, ms: int, value: bytes = b"\x07\x00") -> None:
        self.speaker.append(value * ms * MS)
        self.speaker.end_response()


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch) -> _Rig:
    return _Rig(monkeypatch)


def _heard(rig: _Rig) -> int:
    """Milliseconds of the response the device played."""
    return rig.device.played.count(b"\x07") // MS


def test_a_hold_of_70_ms_leaves_no_hole(rig: _Rig) -> None:
    rig.say(400)
    for _ in range(3):
        for _ in range(5):
            rig.run(10)
        rig.run(70, held=True)
        rig.stream.poll()
    for _ in range(30):
        rig.run(10)
    start = rig.device.played.index(b"\x07")
    assert rig.device.played[start : start + 800 * MS] == b"\x07\x00" * 400 * MS


def test_each_piece_is_dated_when_the_device_takes_it(rig: _Rig) -> None:
    for _ in range(60):
        rig.run(10)
    rig.written.clear()
    rig.say(40)
    rig.stream.poll()
    for _ in range(20):
        rig.run(10)
    at = next(
        date + pcm.index(b"\x07") / (2 * RATE) for date, pcm in rig.written if b"\x07" in pcm
    )
    heard = rig.device.played.index(b"\x07") / (2 * RATE)
    assert at == pytest.approx(100 + heard, abs=0.0005)


def test_a_hole_moves_the_dates_of_what_follows_by_its_length(
    rig: _Rig, caplog: pytest.LogCaptureFixture
) -> None:
    for _ in range(60):
        rig.run(10)
    (at, pcm) = rig.written[-1]
    with caplog.at_level(logging.WARNING, logger="roomkit.voice.local"):
        rig.run(125, held=True)
        rig.stream.poll()
    (after, _) = rig.written[-1]
    hole = after - (at + len(pcm) / (2 * RATE))
    assert hole == pytest.approx(0.125 - 0.085, abs=0.001)
    assert caplog.text.count("output underflow") == 1


def test_a_block_is_played_once_the_device_took_it(rig: _Rig) -> None:
    rig.blocks.clear()
    rig.say(40)
    rig.run(10)  # given to the device, behind what it already had
    assert not any(b.written for b in rig.blocks)
    while not any(b.drained for b in rig.blocks):
        rig.run(10)
        counted = sum(b.written for b in rig.blocks) // (2 * MS)
        assert counted <= _heard(rig) <= counted + 20 + 10
    assert _heard(rig) == 40


def test_playing_goes_on_until_the_last_audio_was_taken(rig: _Rig) -> None:
    """A silent block given before a response must not say nothing is queued."""
    rig.blocks.clear()
    rig.say(40)
    rig.run(10)
    while not any(b.written for b in rig.blocks):
        rig.run(10)
    before = rig.blocks[: next(i for i, b in enumerate(rig.blocks) if b.written)]
    assert before and all(b.queued for b in before)


def test_a_cut_is_heard_within_what_the_buffer_keeps(rig: _Rig) -> None:
    rig.say(2000)
    for _ in range(30):
        rig.run(10)
    heard = _heard(rig)
    rig.speaker.flush()
    rig.blocks.clear()
    for _ in range(40):
        rig.run(10)
    assert 0 < _heard(rig) - heard <= 85
    # Still an echo's reference, no longer the response's audio: counted, it would
    # open a playback the next barge-in finds.
    assert any(any(b.data) for b in rig.blocks)
    assert not any(b.written or b.drained for b in rig.blocks)
    assert [b.flushed for b in rig.blocks].count(True) == 1


def test_the_rest_of_a_block_cut_while_it_was_given_is_silence(rig: _Rig) -> None:
    rig.say(2000)
    for _ in range(31):
        rig.run(5)
    while rig.speaker._given == BLOCK * 2:
        rig.run(5)
    rig.speaker.flush()
    given = len(rig.written)
    for _ in range(40):
        rig.run(10)
    assert not any(any(pcm) for _, pcm in rig.written[given:])


def test_a_wider_margin_is_kept_when_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(FakeSpeaker.__init__, "__kwdefaults__", {"size": 8192, "latency": 0.0})
    rig = _Rig(monkeypatch, latency_ms=200)
    for _ in range(10):
        rig.run(10)
    assert len(rig.device.held) // (2 * MS) == 200


class _ReportsStop(FakeSpeaker):
    reports_stop = True


@pytest.mark.parametrize("device", [FakeSpeaker, _ReportsStop], ids=["alsa", "coreaudio"])
def test_closing_a_speaker_returns_at_once_and_says_it_stopped_once(
    device: type[FakeSpeaker],
) -> None:
    """Whether PortAudio calls the finished callback of a blocking stream or not
    (ALSA does not), the speaker says once that it stopped (RMK-973)."""
    finished: list[bool] = []
    speaker = LocalSpeaker(
        SimpleNamespace(RawOutputStream=device),
        sample_rate=RATE,
        channels=1,
        block_duration_ms=20,
        device=None,
        prebuffer_ms=0,
        on_block=lambda block: None,
        on_written=lambda pcm, at: None,
        on_finished=finished.append,
    )
    speaker.open()
    thread = speaker._stream._thread
    assert isinstance(thread, threading.Thread) and thread.is_alive()
    started = time.monotonic()
    speaker.close()
    assert time.monotonic() - started < 0.5
    assert not thread.is_alive()
    assert finished == [True]


def test_a_device_that_fails_says_so(caplog: pytest.LogCaptureFixture) -> None:
    class Gone(FakeSpeaker):
        @property
        def write_available(self) -> int:
            raise OSError("device unavailable")

    finished = threading.Event()
    speaker = LocalSpeaker(
        SimpleNamespace(RawOutputStream=Gone),
        sample_rate=RATE,
        channels=1,
        block_duration_ms=20,
        device=None,
        prebuffer_ms=0,
        on_block=lambda block: None,
        on_written=lambda pcm, at: None,
        on_finished=lambda closed: finished.set(),
    )
    speaker.open()
    assert finished.wait(2)
    assert not speaker.is_open
    assert "The speaker stopped" in caplog.text
