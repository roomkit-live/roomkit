"""The AEC's reference, placed by counted samples (RFC §12.3.4)."""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from roomkit.voice import _device_clock
from roomkit.voice._device_clock import CountedClock
from roomkit.voice.backends._played_timeline import PlayedTimeline

RATE = 16000
BLOCK = 320
BLOCK_S = 0.02


@pytest.fixture
def now(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    clock = [100.0]
    monkeypatch.setattr(_device_clock, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    return clock


def _watch(clock: CountedClock, now: list[float], blocks: range, late, ppm: float = 0) -> None:
    """Look at each block as it comes, *late()* seconds after it could have."""
    for n in blocks:
        now[0] = 100 + n * BLOCK_S * (1 + ppm * 1e-6) + late()
        clock.look(n * BLOCK)


class TestCountedClock:
    def test_dates_that_wander_never_move_the_count(self, now: list[float]) -> None:
        """A microphone's do, by 1 ms over seconds: followed, they took the echo
        from -34 to -17 dB on a MacBook."""
        rng = random.Random(1)
        clock = CountedClock(RATE)
        _watch(clock, now, range(30), lambda: rng.uniform(0, 0.02))
        settled = clock.at(0)
        _watch(clock, now, range(30, 3000), lambda: rng.uniform(0.0005, 0.02))
        assert clock.at(0) == settled

    def test_a_stream_is_dated_by_its_audio_not_its_opening(self, now: list[float]) -> None:
        clock = CountedClock(RATE)
        clock.look(0)  # the device needs 0.3 s to start
        _watch(clock, now, range(1, 50), lambda: 0.3)
        assert clock.at(0) == pytest.approx(100.3)

    def test_a_hold_does_not_date_what_it_delayed(self, now: list[float]) -> None:
        clock = CountedClock(RATE)
        _watch(clock, now, range(5), lambda: 0)
        now[0] = 100.5
        clock.look(10 * BLOCK)  # read 0.3 s late
        assert clock.at(10 * BLOCK) == pytest.approx(100.2)

    @pytest.mark.parametrize("ppm", [100, -100])
    def test_a_drift_is_followed_one_sample_at_a_time(self, now: list[float], ppm: int) -> None:
        clock = CountedClock(RATE)
        before, steps = None, []
        for n in range(15000):  # five minutes: 30 ms apart
            _watch(clock, now, range(n, n + 1), lambda: 0, ppm)
            if before is not None and n > 30:
                steps.append(abs(clock.at(0) - before))
            before = clock.at(0)
        assert max(steps) == pytest.approx(1 / RATE)
        assert abs(clock.at(n * BLOCK) - now[0]) < 0.006

    def test_after_a_reported_loss_the_date_is_fixed_anew(self, now: list[float]) -> None:
        clock = CountedClock(RATE)
        _watch(clock, now, range(50), lambda: 0)
        clock.restart()
        _watch(clock, now, range(50, 100), lambda: 0.25)
        assert clock.at(0) == pytest.approx(100.25)


def _pcm(first: int, samples: int = BLOCK) -> bytes:
    """Samples numbered from *first*, so a piece says where it comes from."""
    return b"".join((n % 30000 + 1).to_bytes(2, "little") for n in range(first, first + samples))


class TestPlayedTimeline:
    def test_a_frame_reads_what_played_while_it_was_captured(self) -> None:
        timeline = PlayedTimeline(RATE, 2)
        for n in range(10):
            timeline.write(_pcm(n * BLOCK), n * BLOCK_S)
        assert timeline.read(0.05, BLOCK * 2) == _pcm(800)
        assert timeline.read(0.07, BLOCK * 2) == _pcm(1120)

    def test_dates_between_two_samples_skip_and_repeat_none(self) -> None:
        timeline = PlayedTimeline(RATE, 2)
        half = 0.5 / RATE
        for n in range(90):
            timeline.write(_pcm(n * BLOCK), 1000 + n * BLOCK_S + half)
        read = b"".join(timeline.read(1000 + n * BLOCK_S + half, BLOCK * 2) for n in range(90))
        first = int.from_bytes(read[:2], "little") - 1
        assert read[:-4] == _pcm(first, len(read) // 2 - 2)

    def test_a_hole_in_the_speaker_reads_as_silence(self) -> None:
        timeline = PlayedTimeline(RATE, 2)
        timeline.write(_pcm(0), 0)
        timeline.write(_pcm(BLOCK), BLOCK_S + 0.03)
        assert timeline.read(BLOCK_S, BLOCK * 2) == bytes(BLOCK * 2)
        assert timeline.read(2 * BLOCK_S, BLOCK * 2) == bytes(320) + _pcm(BLOCK, 160)

    def test_audio_the_microphone_lost_is_skipped(self) -> None:
        timeline = PlayedTimeline(RATE, 2)
        for n in range(10):
            timeline.write(_pcm(n * BLOCK), n * BLOCK_S)
        timeline.read(0, BLOCK * 2)
        assert timeline.read(BLOCK_S + 0.0375, BLOCK * 2) == _pcm(BLOCK + 600)

    def test_a_frame_older_than_the_speaker_reads_silence(self) -> None:
        timeline = PlayedTimeline(RATE, 2)
        timeline.write(_pcm(0), 5)
        assert timeline.read(1, BLOCK * 2) == bytes(BLOCK * 2)
