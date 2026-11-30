"""The conference mixer: the windowed N→1 sum a realtime provider hears.

Deterministic through ``_mix_once`` — the ticker is a clock around that same
call, and racing wall-clock ticks in a test proves cadence, not mixing.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass

import numpy as np
import pytest
from benchmarks.media import resample as figures

from roomkit.channels._conference_mixer import (
    _RING_WINDOWS,
    ConferenceMixer,
    mix_window,
)
from roomkit.voice.audio_frame import AudioFrame

RATE = 16000
WINDOW_SAMPLES = 320  # 20 ms at 16 kHz
WINDOW_BYTES = WINDOW_SAMPLES * 2
ROOM = "room-1"


@dataclass
class _Lane:
    room_id: str
    track_id: str


class _Capture:
    def __init__(self) -> None:
        self.sent: list[tuple[str, bytes]] = []

    async def __call__(self, room_id: str, data: bytes) -> None:
        self.sent.append((room_id, data))


def pcm(value: int, samples: int = WINDOW_SAMPLES) -> bytes:
    return value.to_bytes(2, "little", signed=True) * samples


def sample_of(data: bytes) -> int:
    return int.from_bytes(data[:2], "little", signed=True)


def make_mixer(capture: _Capture, *, input_sample_rate: int = RATE) -> ConferenceMixer:
    mixer = ConferenceMixer(send=capture)
    mixer.configure(input_sample_rate=input_sample_rate)
    return mixer


def feed_quietly(mixer: ConferenceMixer, lane: _Lane, data: bytes, rate: int = RATE) -> None:
    """Feed a frame and stop the room's clock, so only _mix_once consumes."""
    mixer.feed(lane, AudioFrame(data=data, sample_rate=rate))
    room = mixer._rooms[lane.room_id]
    if room.ticker is not None:
        room.ticker.cancel()
        room.ticker = None


class TestMixWindow:
    def test_a_lone_window_passes_through_untouched(self) -> None:
        window = pcm(1234)
        assert mix_window([window]) is window

    @pytest.mark.parametrize(
        ("samples", "mixed"),
        [
            pytest.param([1000, 2000], int(3000 / math.sqrt(2)), id="two-sqrt2-headroom"),
            pytest.param([1000, 2000, 3000], int(6000 / math.sqrt(3)), id="three-sqrt3-headroom"),
            pytest.param([30000] * 3, 32767, id="hot-sum-clamps"),
            pytest.param([-30000] * 3, -32768, id="hot-negative-sum-clamps"),
        ],
    )
    def test_windows_sum_with_headroom_and_clamp_to_int16(
        self, samples: list[int], mixed: int
    ) -> None:
        assert sample_of(mix_window([pcm(sample) for sample in samples])) == mixed


class TestMixing:
    async def test_one_track_reaches_the_provider_unscaled(self) -> None:
        capture = _Capture()
        mixer = make_mixer(capture)
        feed_quietly(mixer, _Lane(ROOM, "t-1"), pcm(1000))
        assert await mixer._mix_once(ROOM)
        assert capture.sent == [(ROOM, pcm(1000))]

    async def test_two_tracks_mix_into_one_window(self) -> None:
        capture = _Capture()
        mixer = make_mixer(capture)
        feed_quietly(mixer, _Lane(ROOM, "t-1"), pcm(1000))
        feed_quietly(mixer, _Lane(ROOM, "t-2"), pcm(2000))
        await mixer._mix_once(ROOM)
        [(_, data)] = capture.sent
        assert sample_of(data) == int(3000 / math.sqrt(2))

    async def test_a_track_short_of_a_window_sits_out_the_mix(self) -> None:
        capture = _Capture()
        mixer = make_mixer(capture)
        feed_quietly(mixer, _Lane(ROOM, "t-1"), pcm(1000))
        feed_quietly(mixer, _Lane(ROOM, "t-2"), pcm(2000, samples=10))
        await mixer._mix_once(ROOM)
        # One contributor: passthrough, no headroom — the short track's bytes
        # keep their place for the next window.
        assert capture.sent == [(ROOM, pcm(1000))]

    async def test_a_silence_only_window_is_not_forwarded(self) -> None:
        capture = _Capture()
        mixer = make_mixer(capture)
        feed_quietly(mixer, _Lane(ROOM, "t-1"), pcm(1000))
        await mixer._mix_once(ROOM)
        assert await mixer._mix_once(ROOM)  # rings now empty
        assert len(capture.sent) == 1

    async def test_the_ring_drops_oldest_and_counts_windows(self) -> None:
        capture = _Capture()
        mixer = make_mixer(capture)
        lane = _Lane(ROOM, "t-1")
        for value in range(1, 9):  # 8 windows into a 5-window ring
            feed_quietly(mixer, lane, pcm(value * 100))
        assert mixer.dropped_windows(ROOM) == 8 - _RING_WINDOWS
        await mixer._mix_once(ROOM)
        # The oldest surviving window is the 4th fed, not the 1st.
        assert sample_of(capture.sent[0][1]) == 400

    async def test_the_mix_is_resampled_to_the_provider_rate(self) -> None:
        capture = _Capture()
        mixer = make_mixer(capture, input_sample_rate=24000)
        feed_quietly(mixer, _Lane(ROOM, "t-1"), pcm(1000))
        await mixer._mix_once(ROOM)
        [(_, data)] = capture.sent
        assert len(data) == WINDOW_BYTES * 24000 // RATE

    async def test_a_frame_at_the_wrong_rate_is_dropped(self) -> None:
        capture = _Capture()
        mixer = make_mixer(capture)
        lane = _Lane(ROOM, "t-1")
        feed_quietly(mixer, lane, pcm(1000))
        mixer.feed(lane, AudioFrame(data=pcm(2000), sample_rate=8000))
        await mixer._mix_once(ROOM)
        assert capture.sent == [(ROOM, pcm(1000))]

    async def test_a_failing_send_does_not_stop_the_clock(self) -> None:
        async def refuse(room_id: str, data: bytes) -> None:
            raise RuntimeError("provider gone")

        mixer = ConferenceMixer(send=refuse)
        mixer.configure(input_sample_rate=RATE)
        feed_quietly(mixer, _Lane(ROOM, "t-1"), pcm(1000))
        assert await mixer._mix_once(ROOM)


class TestLifecycle:
    async def test_an_inactive_mixer_ignores_frames(self) -> None:
        capture = _Capture()
        mixer = ConferenceMixer(send=capture)
        mixer.feed(_Lane(ROOM, "t-1"), AudioFrame(data=pcm(1000), sample_rate=RATE))
        assert mixer._rooms == {}

    async def test_deactivate_drops_rooms_and_further_frames(self) -> None:
        capture = _Capture()
        mixer = make_mixer(capture)
        feed_quietly(mixer, _Lane(ROOM, "t-1"), pcm(1000))
        mixer.deactivate()
        assert mixer._rooms == {}
        mixer.feed(_Lane(ROOM, "t-1"), AudioFrame(data=pcm(1000), sample_rate=RATE))
        assert mixer._rooms == {}

    async def test_dropping_the_last_track_forgets_the_room(self) -> None:
        capture = _Capture()
        mixer = make_mixer(capture)
        feed_quietly(mixer, _Lane(ROOM, "t-1"), pcm(1000))
        mixer.drop_track(ROOM, "t-1")
        assert ROOM not in mixer._rooms

    async def test_the_ticker_mixes_on_its_own_clock(self) -> None:
        capture = _Capture()
        mixer = make_mixer(capture)
        mixer.feed(_Lane(ROOM, "t-1"), AudioFrame(data=pcm(1000) * 3, sample_rate=RATE))
        await asyncio.sleep(0.1)
        assert capture.sent
        mixer.forget_room(ROOM)


# The rates a mix meets on its way to a provider: the lanes' contract rate
# (wideband, telephony, WebRTC) to a provider's 24 or 16 kHz input. The
# thresholds are the pipeline default's (RMK-2029), which the mix's
# conversion meets too (RMK-2283).
_MIXER_PAIRS = [(16000, 24000), (8000, 24000), (48000, 24000), (48000, 16000), (8000, 16000)]


def _tone_windows(rate: int, hz: float) -> list[bytes]:
    pcm = np.rint(figures.AMPLITUDE * np.sin(2 * np.pi * hz * np.arange(rate) / rate))
    data = pcm.astype(np.int16).tobytes()
    step = 2 * rate // figures.FRAMES_PER_SECOND
    return [data[i : i + step] for i in range(0, len(data) - step + 1, step)]


async def _through_the_mixer(windows: list[bytes], rate: int, provider_rate: int) -> np.ndarray:
    """What the provider hears of one track's *windows*, settled."""
    capture = _Capture()
    mixer = make_mixer(capture, input_sample_rate=provider_rate)
    for window in windows:
        feed_quietly(mixer, _Lane(ROOM, "t-1"), window, rate)
        await mixer._mix_once(ROOM)
    mixer.forget_room(ROOM)
    return figures.settled(
        [np.frombuffer(data, dtype=np.int16).astype(np.float64) for _, data in capture.sent]
    )


class TestResampling:
    @pytest.mark.parametrize(("rate", "provider_rate"), _MIXER_PAIRS)
    async def test_the_mix_reaches_the_provider_as_a_clean_tone(
        self, rate: int, provider_rate: int
    ) -> None:
        heard = await _through_the_mixer(_tone_windows(rate, figures.TONE_HZ), rate, provider_rate)
        assert figures.thdn_db(heard, provider_rate, figures.TONE_HZ) <= figures.THDN_DB

    @pytest.mark.parametrize(("rate", "provider_rate"), [p for p in _MIXER_PAIRS if p[1] < p[0]])
    async def test_the_mix_leaves_out_what_the_provider_s_rate_cannot_carry(
        self, rate: int, provider_rate: int
    ) -> None:
        high = _tone_windows(rate, figures.alias_tone_hz(rate, provider_rate))
        heard = await _through_the_mixer(high, rate, provider_rate)
        sent = np.frombuffer(b"".join(high), dtype=np.int16).astype(np.float64)
        assert figures.level_db(heard, sent) <= figures.ALIAS_DB

    async def test_a_room_mixed_again_does_not_open_with_its_last_mix(self) -> None:
        """The conversion keeps the mix's last samples for its next window:
        a room forgotten takes them with it (RMK-2283)."""
        capture = _Capture()
        mixer = make_mixer(capture, input_sample_rate=24000)
        for window in _tone_windows(RATE, figures.TONE_HZ)[:5]:
            feed_quietly(mixer, _Lane(ROOM, "t-1"), window)
            await mixer._mix_once(ROOM)
        mixer.drop_track(ROOM, "t-1")  # the last track: the room is forgotten
        capture.sent.clear()

        feed_quietly(mixer, _Lane(ROOM, "t-2"), pcm(0))
        await mixer._mix_once(ROOM)

        [(_, opening)] = capture.sent
        assert np.abs(np.frombuffer(opening, dtype=np.int16)).max() == 0
