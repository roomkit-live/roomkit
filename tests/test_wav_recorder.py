"""Tests for WavFileRecorder."""

from __future__ import annotations

import logging
import struct
import tempfile
import wave
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from roomkit.voice.audio_frame import AudioFrame
from roomkit.voice.base import VoiceSession
from roomkit.voice.pipeline import AudioPipeline, AudioPipelineConfig
from roomkit.voice.pipeline.recorder import wav
from roomkit.voice.pipeline.recorder._wav_writer import make_frame_op
from roomkit.voice.pipeline.recorder.base import (
    RecordingChannelMode,
    RecordingConfig,
    RecordingHandle,
    RecordingMode,
    RecordingTrigger,
)
from roomkit.voice.pipeline.recorder.wav import WavFileRecorder


class _Clock:
    """When a tap is captured: a test moves it on instead of sleeping."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    """The recorder's taps read their capture time from a clock the test holds."""
    held = _Clock()
    monkeypatch.setattr(wav, "make_frame_op", partial(make_frame_op, clock=held))
    return held


def _frame(data: bytes = b"\x00\x00", sample_rate: int = 16000) -> AudioFrame:
    return AudioFrame(data=data, sample_rate=sample_rate, channels=1, sample_width=2)


def _session(sid: str = "s1") -> VoiceSession:
    return VoiceSession(id=sid, room_id="r1", participant_id="p1", channel_id="c1")


def _recording_config(**kwargs: Any) -> RecordingConfig:
    """Test storage is declared encrypted; security refusal is tested separately."""
    return RecordingConfig(storage_encrypted_at_rest=True, **kwargs)


def _pcm_silence(num_samples: int, sample_width: int = 2) -> bytes:
    """Generate silence PCM bytes."""
    return b"\x00" * (num_samples * sample_width)


def _pcm_tone(num_samples: int, value: int = 1000, sample_width: int = 2) -> bytes:
    """Generate constant-value PCM bytes (16-bit signed)."""
    fmt = "<h" if sample_width == 2 else "<b"
    return b"".join(struct.pack(fmt, value) for _ in range(num_samples))


class TestWavFileRecorderBasic:
    def test_name(self) -> None:
        recorder = WavFileRecorder()
        assert recorder.name == "WavFileRecorder"

    def test_start_returns_handle(self, tmp_path: Path) -> None:
        recorder = WavFileRecorder()
        config = _recording_config(storage=str(tmp_path))
        handle = recorder.start(_session(), config)

        assert handle.id
        assert handle.session_id == "s1"
        assert handle.state == "recording"
        assert handle.started_at is not None
        assert handle.path

    def test_stop_without_data_returns_empty_result(self, tmp_path: Path) -> None:
        recorder = WavFileRecorder()
        config = _recording_config(storage=str(tmp_path))
        handle = recorder.start(_session(), config)
        result = recorder.stop(handle)

        assert result.id == handle.id
        assert result.duration_seconds == 0.0
        assert result.urls == []

    def test_stop_unknown_handle(self) -> None:
        from roomkit.voice.pipeline.recorder.base import RecordingHandle

        recorder = WavFileRecorder()
        handle = RecordingHandle(id="nonexistent", session_id="s1")
        result = recorder.stop(handle)
        assert result.id == "nonexistent"
        assert result.urls == []

    def test_file_naming_contains_session_id(self, tmp_path: Path) -> None:
        recorder = WavFileRecorder()
        config = _recording_config(storage=str(tmp_path))
        handle = recorder.start(_session("my-session"), config)
        assert "my-session" in handle.path

    def test_creates_output_directory(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "sub" / "dir"
        recorder = WavFileRecorder()
        config = _recording_config(storage=str(out_dir))
        recorder.start(_session(), config)
        assert out_dir.exists()

    def test_default_storage_uses_tempdir(self) -> None:
        recorder = WavFileRecorder()
        config = _recording_config()
        handle = recorder.start(_session(), config)
        # Should not raise, path should be set
        assert handle.path
        recorder.stop(handle)

    @pytest.mark.parametrize(
        ("storage", "refusal"),
        [
            ("{tmp}/volume/app/../recordings", "Storage path must not contain '..'"),
            ("../recordings", "Storage path must not contain '..'"),
            ("s3://recordings/calls", "Storage must be a directory, not a URL"),
            ("gcs://recordings", "Storage must be a directory, not a URL"),
        ],
    )
    def test_a_storage_that_is_no_directory_is_refused_and_nothing_is_written(
        self,
        storage: str,
        refusal: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A ``storage`` with '..', or a URL, is a configuration error (RFC §12.3.7).

        A '..' used to be swapped for the temp directory (RMK-569), and a URL
        was read as a relative path (RMK-2030): ``s3://recordings`` wrote into
        ``./s3:/recordings``. Either way the recording landed in the clear on
        local disk, outside the storage declared encrypted. The voice pipeline
        logs the refusal and the call goes on unrecorded, as for any refused
        start.
        """
        temp_dir = tmp_path / "tmp"
        temp_dir.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(temp_dir))
        cwd = tmp_path / "cwd"
        cwd.mkdir()
        monkeypatch.chdir(cwd)
        recorder = WavFileRecorder()
        config = _recording_config(storage=storage.format(tmp=tmp_path))
        pipeline = AudioPipeline(AudioPipelineConfig(recorder=recorder, recording_config=config))
        started: list[RecordingHandle] = []
        pipeline.on_recording_started(lambda _session, handle: started.append(handle))
        session = _session()

        with caplog.at_level(logging.ERROR, logger="roomkit.voice.pipeline"):
            pipeline.on_session_active(session)
        pipeline.process_inbound(session, _frame(_pcm_tone(320)))
        recorder.close()

        assert list(tmp_path.rglob("*.wav")) == []
        assert started == []
        assert refusal in caplog.text


class TestMixedMode:
    def test_inbound_only(self, tmp_path: Path) -> None:
        recorder = WavFileRecorder()
        config = _recording_config(
            storage=str(tmp_path),
            channels=RecordingChannelMode.MIXED,
        )
        handle = recorder.start(_session(), config)

        data = _pcm_tone(100, value=500)
        recorder.tap_inbound(handle, _frame(data))
        result = recorder.stop(handle)

        assert len(result.urls) == 1
        assert result.duration_seconds > 0
        assert result.size_bytes > 0
        assert result.mode == RecordingChannelMode.MIXED

        # Verify WAV is readable
        with wave.open(result.urls[0], "rb") as w:
            assert w.getnchannels() == 1
            assert w.getsampwidth() == 2
            assert w.getframerate() == 16000
            assert w.getnframes() == 100

    def test_mixed_sums_both_directions(self, tmp_path: Path) -> None:
        recorder = WavFileRecorder()
        config = _recording_config(
            storage=str(tmp_path),
            channels=RecordingChannelMode.MIXED,
        )
        handle = recorder.start(_session(), config)

        inbound = _pcm_tone(10, value=1000)
        outbound = _pcm_tone(10, value=500)
        recorder.tap_inbound(handle, _frame(inbound))
        recorder.tap_outbound(handle, _frame(outbound))
        result = recorder.stop(handle)

        with wave.open(result.urls[0], "rb") as w:
            frames = w.readframes(10)

        # Sum of 1000 and 500 = 1500
        for i in range(10):
            sample = struct.unpack_from("<h", frames, i * 2)[0]
            assert sample == 1500

    def test_mixed_pads_shorter_buffer(self, tmp_path: Path) -> None:
        recorder = WavFileRecorder()
        config = _recording_config(
            storage=str(tmp_path),
            channels=RecordingChannelMode.MIXED,
        )
        handle = recorder.start(_session(), config)

        inbound = _pcm_tone(20, value=1000)
        outbound = _pcm_tone(10, value=500)
        recorder.tap_inbound(handle, _frame(inbound))
        recorder.tap_outbound(handle, _frame(outbound))
        result = recorder.stop(handle)

        with wave.open(result.urls[0], "rb") as w:
            assert w.getnframes() == 20
            frames = w.readframes(20)

        # First 10 samples: 1000 + 500 = 1500
        for i in range(10):
            sample = struct.unpack_from("<h", frames, i * 2)[0]
            assert sample == 1500

        # Last 10 samples: 1000 + 0 = 1000
        for i in range(10, 20):
            sample = struct.unpack_from("<h", frames, i * 2)[0]
            assert sample == 1000

    def test_mixed_clamps_on_overflow(self, tmp_path: Path) -> None:
        recorder = WavFileRecorder()
        config = _recording_config(
            storage=str(tmp_path),
            channels=RecordingChannelMode.MIXED,
        )
        handle = recorder.start(_session(), config)

        inbound = _pcm_tone(10, value=30000)
        outbound = _pcm_tone(10, value=20000)
        recorder.tap_inbound(handle, _frame(inbound))
        recorder.tap_outbound(handle, _frame(outbound))
        result = recorder.stop(handle)

        with wave.open(result.urls[0], "rb") as w:
            frames = w.readframes(10)

        # 30000 + 20000 = 50000 > 32767, clamped to 32767
        for i in range(10):
            sample = struct.unpack_from("<h", frames, i * 2)[0]
            assert sample == 32767


class TestSeparateMode:
    def test_creates_two_files(self, tmp_path: Path) -> None:
        recorder = WavFileRecorder()
        config = _recording_config(
            storage=str(tmp_path),
            channels=RecordingChannelMode.SEPARATE,
        )
        handle = recorder.start(_session(), config)

        data = _pcm_tone(50)
        recorder.tap_inbound(handle, _frame(data))
        recorder.tap_outbound(handle, _frame(data))
        result = recorder.stop(handle)

        assert len(result.urls) == 2
        assert any("inbound" in u for u in result.urls)
        assert any("outbound" in u for u in result.urls)
        assert result.mode == RecordingChannelMode.SEPARATE

        for url in result.urls:
            with wave.open(url, "rb") as w:
                assert w.getnchannels() == 1
                assert w.getnframes() == 50

    def test_inbound_only_creates_one_file(self, tmp_path: Path) -> None:
        recorder = WavFileRecorder()
        config = _recording_config(
            storage=str(tmp_path),
            channels=RecordingChannelMode.SEPARATE,
            mode=RecordingMode.INBOUND_ONLY,
        )
        handle = recorder.start(_session(), config)

        recorder.tap_inbound(handle, _frame(_pcm_tone(50)))
        recorder.tap_outbound(handle, _frame(_pcm_tone(50)))  # should be ignored
        result = recorder.stop(handle)

        assert len(result.urls) == 1
        assert "inbound" in result.urls[0]


class TestStereoMode:
    def test_stereo_wav_has_two_channels(self, tmp_path: Path) -> None:
        recorder = WavFileRecorder()
        config = _recording_config(
            storage=str(tmp_path),
            channels=RecordingChannelMode.STEREO,
        )
        handle = recorder.start(_session(), config)

        inbound = _pcm_tone(10, value=1000)
        outbound = _pcm_tone(10, value=500)
        recorder.tap_inbound(handle, _frame(inbound))
        recorder.tap_outbound(handle, _frame(outbound))
        result = recorder.stop(handle)

        assert len(result.urls) == 1
        assert result.mode == RecordingChannelMode.STEREO

        with wave.open(result.urls[0], "rb") as w:
            assert w.getnchannels() == 2
            assert w.getnframes() == 10
            frames = w.readframes(10)

        # Verify interleaving: L=inbound, R=outbound
        for i in range(10):
            left = struct.unpack_from("<h", frames, i * 4)[0]
            right = struct.unpack_from("<h", frames, i * 4 + 2)[0]
            assert left == 1000
            assert right == 500

    def test_stereo_pads_shorter_buffer(self, tmp_path: Path) -> None:
        recorder = WavFileRecorder()
        config = _recording_config(
            storage=str(tmp_path),
            channels=RecordingChannelMode.STEREO,
        )
        handle = recorder.start(_session(), config)

        recorder.tap_inbound(handle, _frame(_pcm_tone(20, value=100)))
        recorder.tap_outbound(handle, _frame(_pcm_tone(10, value=200)))
        result = recorder.stop(handle)

        with wave.open(result.urls[0], "rb") as w:
            assert w.getnframes() == 20
            frames = w.readframes(20)

        # Last 10 right-channel samples should be 0 (silence padding)
        for i in range(10, 20):
            right = struct.unpack_from("<h", frames, i * 4 + 2)[0]
            assert right == 0


class TestRecordingMode:
    def test_inbound_only_ignores_outbound(self, tmp_path: Path) -> None:
        recorder = WavFileRecorder()
        config = _recording_config(
            storage=str(tmp_path),
            mode=RecordingMode.INBOUND_ONLY,
            channels=RecordingChannelMode.MIXED,
        )
        handle = recorder.start(_session(), config)

        recorder.tap_inbound(handle, _frame(_pcm_tone(50, value=100)))
        recorder.tap_outbound(handle, _frame(_pcm_tone(50, value=200)))
        result = recorder.stop(handle)

        with wave.open(result.urls[0], "rb") as w:
            frames = w.readframes(50)

        # Should only have inbound data (value=100), outbound was ignored.
        # With only one direction, _write_mixed writes it directly (no averaging).
        for i in range(50):
            sample = struct.unpack_from("<h", frames, i * 2)[0]
            assert sample == 100

    def test_outbound_only_ignores_inbound(self, tmp_path: Path) -> None:
        recorder = WavFileRecorder()
        config = _recording_config(
            storage=str(tmp_path),
            mode=RecordingMode.OUTBOUND_ONLY,
            channels=RecordingChannelMode.MIXED,
        )
        handle = recorder.start(_session(), config)

        recorder.tap_inbound(handle, _frame(_pcm_tone(50, value=100)))
        recorder.tap_outbound(handle, _frame(_pcm_tone(50, value=200)))
        result = recorder.stop(handle)

        with wave.open(result.urls[0], "rb") as w:
            frames = w.readframes(50)

        # Only outbound (200), inbound ignored — written directly (no averaging).
        for i in range(50):
            sample = struct.unpack_from("<h", frames, i * 2)[0]
            assert sample == 200


class TestSpeechOnlyWarning:
    def test_speech_only_trigger_logs_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        recorder = WavFileRecorder()
        config = _recording_config(
            storage=str(tmp_path),
            trigger=RecordingTrigger.SPEECH_ONLY,
        )
        with caplog.at_level("WARNING", logger="roomkit.voice.pipeline.recorder.wav"):
            recorder.start(_session(), config)

        assert "SPEECH_ONLY" in caplog.text


class TestDuration:
    def test_duration_calculation(self, tmp_path: Path) -> None:
        recorder = WavFileRecorder()
        config = _recording_config(
            storage=str(tmp_path),
            channels=RecordingChannelMode.MIXED,
        )
        handle = recorder.start(_session(), config)

        # 16000 samples at 16kHz = 1.0 second
        data = _pcm_silence(16000)
        recorder.tap_inbound(handle, _frame(data))
        result = recorder.stop(handle)

        assert result.duration_seconds == pytest.approx(1.0)

    def test_duration_separate_mode(self, tmp_path: Path, clock: _Clock) -> None:
        recorder = WavFileRecorder()
        config = _recording_config(
            storage=str(tmp_path),
            channels=RecordingChannelMode.SEPARATE,
        )
        handle = recorder.start(_session(), config)

        # Both start at once: the 0.5 s answer tapped as it is synthesized,
        # the mic's 1 s tapped once captured, 1 s later.
        recorder.tap_outbound(handle, _frame(_pcm_silence(8000)))
        clock.now += 1.0
        recorder.tap_inbound(handle, _frame(_pcm_silence(16000)))
        result = recorder.stop(handle)

        # Duration should be the longer one
        assert result.duration_seconds == pytest.approx(1.0)


class TestResetAndClose:
    def test_reset_stops_active_sessions(self, tmp_path: Path) -> None:
        recorder = WavFileRecorder()
        config = _recording_config(
            storage=str(tmp_path),
            channels=RecordingChannelMode.SEPARATE,
        )
        handle = recorder.start(_session(), config)
        recorder.tap_inbound(handle, _frame(_pcm_tone(50)))
        recorder.reset()

        # Session should be gone
        assert handle.id not in recorder._active

    def test_close_stops_all(self, tmp_path: Path) -> None:
        recorder = WavFileRecorder()
        config = _recording_config(storage=str(tmp_path))
        recorder.start(_session("s1"), config)
        recorder.start(_session("s2"), config)
        recorder.close()
        assert len(recorder._active) == 0


class TestAllMode:
    def test_creates_three_files(self, tmp_path: Path) -> None:
        recorder = WavFileRecorder()
        config = _recording_config(
            storage=str(tmp_path),
            channels=RecordingChannelMode.ALL,
        )
        handle = recorder.start(_session(), config)

        inbound = _pcm_tone(50, value=1000)
        outbound = _pcm_tone(50, value=500)
        recorder.tap_inbound(handle, _frame(inbound))
        recorder.tap_outbound(handle, _frame(outbound))
        result = recorder.stop(handle)

        assert len(result.urls) == 3
        assert any("inbound" in u for u in result.urls)
        assert any("outbound" in u for u in result.urls)
        assert any("mixed" in u for u in result.urls)
        assert result.mode == RecordingChannelMode.ALL

    def test_all_files_are_valid_wav(self, tmp_path: Path) -> None:
        recorder = WavFileRecorder()
        config = _recording_config(
            storage=str(tmp_path),
            channels=RecordingChannelMode.ALL,
        )
        handle = recorder.start(_session(), config)

        recorder.tap_inbound(handle, _frame(_pcm_tone(100, value=1000)))
        recorder.tap_outbound(handle, _frame(_pcm_tone(100, value=500)))
        result = recorder.stop(handle)

        for url in result.urls:
            with wave.open(url, "rb") as w:
                assert w.getnchannels() == 1
                assert w.getsampwidth() == 2
                assert w.getframerate() == 16000

    def test_mixed_file_contains_both_tracks(self, tmp_path: Path) -> None:
        recorder = WavFileRecorder()
        config = _recording_config(
            storage=str(tmp_path),
            channels=RecordingChannelMode.ALL,
        )
        handle = recorder.start(_session(), config)

        recorder.tap_inbound(handle, _frame(_pcm_tone(100, value=1000)))
        recorder.tap_outbound(handle, _frame(_pcm_tone(100, value=500)))
        result = recorder.stop(handle)

        mixed_url = [u for u in result.urls if "mixed" in u][0]
        with wave.open(mixed_url, "rb") as w:
            total = w.getnframes()
            frames = w.readframes(total)

        # Mixed file should be longer than either track alone (silence padding)
        # and should contain non-zero samples from both tracks
        samples = [struct.unpack_from("<h", frames, i * 2)[0] for i in range(total)]
        assert any(s >= 1000 for s in samples), "Should contain inbound tone"
        assert total >= 100, "Should have at least as many frames as the tone"

    def test_duration_uses_longer_stream(self, tmp_path: Path, clock: _Clock) -> None:
        recorder = WavFileRecorder()
        config = _recording_config(
            storage=str(tmp_path),
            channels=RecordingChannelMode.ALL,
        )
        handle = recorder.start(_session(), config)

        # Both start at once: the answer tapped as synthesized, the mic's
        # second tapped once captured.
        recorder.tap_outbound(handle, _frame(_pcm_silence(8000)))  # 0.5s
        clock.now += 1.0
        recorder.tap_inbound(handle, _frame(_pcm_silence(16000)))  # 1s
        result = recorder.stop(handle)

        assert result.duration_seconds == pytest.approx(1.0)


class TestSilenceInsertion:
    def test_gap_between_taps_inserts_silence(self, tmp_path: Path, clock: _Clock) -> None:
        """When there's a significant gap between taps, silence should be inserted."""

        recorder = WavFileRecorder()
        config = _recording_config(
            storage=str(tmp_path),
            channels=RecordingChannelMode.MIXED,
        )
        handle = recorder.start(_session(), config)

        # First tap: 100 samples of tone
        tone = _pcm_tone(100, value=1000)
        recorder.tap_inbound(handle, _frame(tone))

        # Wait 200ms — well above the 30ms threshold, should become silence
        clock.now += 0.2

        # Second tap: 100 samples of tone
        recorder.tap_inbound(handle, _frame(tone))
        result = recorder.stop(handle)

        with wave.open(result.urls[0], "rb") as w:
            total_frames = w.getnframes()
            all_data = w.readframes(total_frames)

        # Total should be: 100 (tone) + ~3200 (silence at 16kHz * 0.2s) + 100 (tone)
        assert total_frames > 200  # Must be more than just the two tone blocks
        expected_silence_samples = int(16000 * 0.2)
        assert total_frames == pytest.approx(200 + expected_silence_samples, abs=500)

        # First 100 samples should be tone (non-zero)
        first_sample = struct.unpack_from("<h", all_data, 0)[0]
        assert first_sample == 1000

        # Middle should contain silence (zero)
        mid_offset = 150 * 2  # sample 150 should be in the silence region
        mid_sample = struct.unpack_from("<h", all_data, mid_offset)[0]
        assert mid_sample == 0

    @pytest.mark.parametrize("gap", [0.0, 0.02], ids=["back-to-back", "within-jitter"])
    def test_small_gap_no_silence(self, tmp_path: Path, clock: _Clock, gap: float) -> None:
        """Gaps below the threshold (30ms) should NOT insert silence — they're jitter."""
        recorder = WavFileRecorder()
        config = _recording_config(
            storage=str(tmp_path),
            channels=RecordingChannelMode.MIXED,
        )
        handle = recorder.start(_session(), config)

        tone = _pcm_tone(100, value=1000)
        recorder.tap_inbound(handle, _frame(tone))
        clock.now += gap
        recorder.tap_inbound(handle, _frame(tone))
        result = recorder.stop(handle)

        with wave.open(result.urls[0], "rb") as w:
            total_frames = w.getnframes()

        # Exactly the two tones: no silence inserted
        assert total_frames == 200

    @pytest.mark.parametrize(
        ("before", "pause", "after", "silence"),
        [(100, 0.0675, 100, 0), (5, 0.08, 1, 0), (5, 0.5, 1, 6400)],
        ids=["a-stall-inside-a-burst", "a-pause-the-burst-covers", "a-pause-past-the-burst"],
    )
    def test_a_pause_counts_from_the_audio_already_written(
        self,
        tmp_path: Path,
        clock: _Clock,
        before: int,
        pause: float,
        after: int,
        silence: int,
    ) -> None:
        """Frames tapped faster than real time (a burst) reach past their last
        tap: a pause counts from where their audio ends, never from that tap.
        It counted from the tap: a runner stalled 67.5 ms inside a burst of
        200 frames of 20 ms wrote 760 samples of silence into it (RMK-2571)."""
        recorder = WavFileRecorder()
        config = _recording_config(storage=str(tmp_path), channels=RecordingChannelMode.SEPARATE)
        handle = recorder.start(_session(), config)
        frame = _pcm_tone(320)  # 20 ms at 16 kHz
        for _ in range(before):
            recorder.tap_inbound(handle, _frame(frame))
        clock.now += pause
        for _ in range(after):
            recorder.tap_inbound(handle, _frame(frame))
        result = recorder.stop(handle)
        recorder.close()

        inbound = next(url for url in result.urls if "inbound" in url)
        with wave.open(inbound, "rb") as w:
            written = w.getnframes()
        assert written == pytest.approx((before + after) * 320 + silence, abs=1)

    def test_a_source_slower_than_the_clock_adds_no_silence(
        self, tmp_path: Path, clock: _Clock
    ) -> None:
        """A source whose clock runs 2.5% slow taps a 20 ms frame every
        20.5 ms: each frame is late within the jitter threshold, and the
        audio is taken to reach its tap, so the lateness never adds up to a
        pause (RMK-2571). Counted from where the audio reaches alone, it
        would add up past the threshold every 61 frames, and be written as
        silence the source never made."""
        recorder = WavFileRecorder()
        config = _recording_config(storage=str(tmp_path), channels=RecordingChannelMode.SEPARATE)
        handle = recorder.start(_session(), config)
        frame = _pcm_tone(320)  # 20 ms at 16 kHz
        for _ in range(300):
            recorder.tap_inbound(handle, _frame(frame))
            clock.now += 0.0205
        result = recorder.stop(handle)
        recorder.close()

        inbound = next(url for url in result.urls if "inbound" in url)
        with wave.open(inbound, "rb") as w:
            assert w.getnframes() == 300 * 320

    def test_outbound_gap_inserts_silence(self, tmp_path: Path, clock: _Clock) -> None:
        """Outbound track should also insert silence for gaps."""

        recorder = WavFileRecorder()
        config = _recording_config(
            storage=str(tmp_path),
            channels=RecordingChannelMode.SEPARATE,
        )
        handle = recorder.start(_session(), config)

        tone = _pcm_tone(100, value=500)
        recorder.tap_outbound(handle, _frame(tone))
        clock.now += 0.2
        recorder.tap_outbound(handle, _frame(tone))
        result = recorder.stop(handle)

        outbound_url = [u for u in result.urls if "outbound" in u][0]
        with wave.open(outbound_url, "rb") as w:
            total_frames = w.getnframes()

        # Should have silence gap between the two taps
        assert total_frames > 200

    @pytest.mark.parametrize(
        ("mode", "inbound_first"),
        [
            (RecordingChannelMode.STEREO, True),
            (RecordingChannelMode.STEREO, False),
            (RecordingChannelMode.MIXED, True),
        ],
        ids=["stereo-outbound-starts-later", "stereo-inbound-starts-later", "mixed"],
    )
    def test_a_direction_starting_later_starts_after_silence(
        self, tmp_path: Path, clock: _Clock, mode: RecordingChannelMode, inbound_first: bool
    ) -> None:
        """Both directions count from the recording's start: one whose first
        frame plays 0.5 s after the other's starts 0.5 s into the file,
        where the other's audio of that moment is. An inbound frame is
        tapped once captured, an outbound one as it is synthesized, before it
        plays. It started at 0, whatever its tap: an agent first heard 1 s
        into a call was 1 s off the caller for the whole file (RMK-2572)."""
        recorder = WavFileRecorder()
        config = _recording_config(storage=str(tmp_path), channels=mode)
        handle = recorder.start(_session(), config)
        taps = []
        for i in range(50):  # 1 s of 20 ms frames, the later direction from 0.5 s
            plays_at = i * 0.02
            for inbound in (True, False):
                if inbound != inbound_first and i < 25:
                    continue
                value = 100 if inbound == inbound_first else 3000
                tapped_at = plays_at + 0.02 if inbound else plays_at
                taps.append((tapped_at, inbound, value))
        for tapped_at, inbound, value in sorted(taps, key=lambda tap: tap[0]):
            clock.now = 1000.0 + tapped_at
            tap = recorder.tap_inbound if inbound else recorder.tap_outbound
            tap(handle, _frame(_pcm_tone(320, value=value)))
        result = recorder.stop(handle)
        recorder.close()

        with wave.open(result.urls[0], "rb") as w:
            data = w.readframes(w.getnframes())
        if mode == RecordingChannelMode.MIXED:
            samples = [struct.unpack_from("<h", data, i)[0] for i in range(0, len(data), 2)]
            heard = samples.index(3100)  # both directions summed
        else:
            column = 2 if inbound_first else 0  # the later direction's channel
            samples = [struct.unpack_from("<h", data, i)[0] for i in range(column, len(data), 4)]
            heard = samples.index(3000)
        assert heard == pytest.approx(25 * 320, abs=1)

    @pytest.mark.parametrize(
        ("taps", "heard"),
        [
            # The caller's mic from 0 s; the agent's answers synthesized whole:
            # 2 s tapped at 1 s, 1 s tapped at 6 s.
            (
                [(0.02 + i * 0.02, True, 100, 0.02) for i in range(400)]
                + [(1.0, False, 2000, 2.0), (6.0, False, 3000, 1.0)],
                [("right", 2000, 1.0), ("right", 3000, 6.0)],
            ),
            # The same answers in 200 ms chunks, synthesized 10 ms apart.
            (
                [(0.02 + i * 0.02, True, 100, 0.02) for i in range(400)]
                + [(1.0 + k * 0.01, False, 2000, 0.2) for k in range(10)]
                + [(6.0 + k * 0.01, False, 3000, 0.2) for k in range(5)],
                [("right", 2000, 1.0), ("right", 3000, 6.0)],
            ),
            # The agent greets first, 2 s tapped at 0 s; the caller's mic from
            # 0.5 s.
            (
                [(0.52 + i * 0.02, True, 100, 0.02) for i in range(400)]
                + [(0.0, False, 2000, 2.0), (6.0, False, 3000, 1.0)],
                [("right", 2000, 0.0), ("left", 100, 0.5), ("right", 3000, 6.0)],
            ),
        ],
        ids=["whole-answers", "answers-in-chunks", "greeting-first"],
    )
    def test_an_answer_lands_where_it_plays(
        self,
        tmp_path: Path,
        clock: _Clock,
        taps: list[tuple[float, bool, int, float]],
        heard: list[tuple[str, int, float]],
    ) -> None:
        """A TTS chunk is tapped as it is synthesized, before it plays: it
        lands where it starts playing, at its tap or once the answer written
        before it ends, beside the caller's audio of that moment. Taken to
        end at its tap, an answer landed early by its first chunk's length,
        and a greeting before the caller pushed the caller 2 s late
        (RMK-2572)."""
        recorder = WavFileRecorder()
        config = _recording_config(storage=str(tmp_path), channels=RecordingChannelMode.STEREO)
        handle = recorder.start(_session(), config)
        for tapped_at, inbound, value, seconds in sorted(taps, key=lambda tap: tap[0]):
            clock.now = 1000.0 + tapped_at
            tap = recorder.tap_inbound if inbound else recorder.tap_outbound
            tap(handle, _frame(_pcm_tone(int(16000 * seconds), value=value)))
        result = recorder.stop(handle)
        recorder.close()

        with wave.open(result.urls[0], "rb") as w:
            data = w.readframes(w.getnframes())
        channels = {
            side: [struct.unpack_from("<h", data, i)[0] for i in range(offset, len(data), 4)]
            for side, offset in (("left", 0), ("right", 2))
        }
        landed = [channels[side].index(value) / 16000 for side, value, _ in heard]
        # Within two samples: a gap is cut to whole samples.
        assert landed == pytest.approx([at for _, _, at in heard], abs=2 / 16000)


class TestSilenceGapEdgeCases:
    def test_separate_inbound_gap_inserts_silence(self, tmp_path: Path, clock: _Clock) -> None:
        """SEPARATE mode inbound track should insert silence for gaps."""

        recorder = WavFileRecorder()
        config = _recording_config(
            storage=str(tmp_path),
            channels=RecordingChannelMode.SEPARATE,
        )
        handle = recorder.start(_session(), config)

        tone = _pcm_tone(100, value=1000)
        recorder.tap_inbound(handle, _frame(tone))
        clock.now += 0.2
        recorder.tap_inbound(handle, _frame(tone))
        result = recorder.stop(handle)

        inbound_url = [u for u in result.urls if "inbound" in u][0]
        with wave.open(inbound_url, "rb") as w:
            total_frames = w.getnframes()

        # Should have silence gap between the two taps
        assert total_frames > 200

    def test_non_separate_outbound_gap_inserts_silence(
        self, tmp_path: Path, clock: _Clock
    ) -> None:
        """Non-SEPARATE (MIXED) outbound track should insert silence for gaps."""

        recorder = WavFileRecorder()
        config = _recording_config(
            storage=str(tmp_path),
            channels=RecordingChannelMode.MIXED,
        )
        handle = recorder.start(_session(), config)

        tone = _pcm_tone(100, value=500)
        recorder.tap_outbound(handle, _frame(tone))
        clock.now += 0.2
        recorder.tap_outbound(handle, _frame(tone))
        result = recorder.stop(handle)

        with wave.open(result.urls[0], "rb") as w:
            total_frames = w.getnframes()

        # Outbound-only mixed file should have silence inserted
        assert total_frames > 200


class TestWriterThread:
    """The taps only enqueue; the writer thread owns every disk touch."""

    def test_stop_drains_every_pending_frame(self, tmp_path: Path, clock: _Clock) -> None:
        """stop() queues behind the frames, so the file it reports is complete.
        Its taps are captured at one instant: the drain, not the time between
        them, is what it reads."""
        recorder = WavFileRecorder()
        config = _recording_config(storage=str(tmp_path), channels=RecordingChannelMode.SEPARATE)
        handle = recorder.start(_session(), config)
        n_frames, samples_per_frame = 200, 320
        for _ in range(n_frames):
            recorder.tap_inbound(handle, _frame(_pcm_tone(samples_per_frame)))
        result = recorder.stop(handle)
        recorder.close()

        assert result.urls
        with wave.open(result.urls[0], "rb") as w:
            assert w.getnframes() == n_frames * samples_per_frame

    def test_mixed_mode_spools_to_disk_and_cleans_up(self, tmp_path: Path) -> None:
        """MIXED memory stays flat: directions spool to .raw files that the
        finalisation consumes and deletes."""
        recorder = WavFileRecorder()
        config = _recording_config(storage=str(tmp_path), channels=RecordingChannelMode.MIXED)
        handle = recorder.start(_session(), config)
        for _ in range(50):
            recorder.tap_inbound(handle, _frame(_pcm_tone(320)))
            recorder.tap_outbound(handle, _frame(_pcm_tone(320)))
        result = recorder.stop(handle)
        recorder.close()

        assert result.urls and Path(result.urls[0]).exists()
        assert not list(tmp_path.glob("*.raw"))

    def test_a_full_queue_drops_frames_instead_of_blocking(self) -> None:
        """Recording observes the call; it must never become a brake on it."""
        from roomkit.voice.pipeline.recorder._wav_writer import (
            WavWriterThread,
            make_frame_op,
        )

        writer = WavWriterThread()
        # Never started: nothing drains, so a tiny queue fills deterministically.
        import queue as _queue

        writer._queue = _queue.Queue(maxsize=2)
        op = make_frame_op(
            "rec-1", inbound=True, data=b"\x00\x00", sample_rate=16000, channels=1, sample_width=2
        )
        writer.submit_frame(op)
        writer.submit_frame(op)
        writer.submit_frame(op)  # refused: queue full
        writer.submit_frame(op)  # refused again
        assert writer.tap_drops["rec-1"] == 2
