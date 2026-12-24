"""Tests for VAD debug logging in EnergyVADProvider."""

from __future__ import annotations

import logging
import struct
from typing import Any

from roomkit.voice.audio_frame import AudioFrame
from roomkit.voice.pipeline.vad.energy import EnergyVADProvider

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_frame(
    amplitude: int = 0,
    n_samples: int = 320,
    sample_rate: int = 16000,
) -> AudioFrame:
    """Create an AudioFrame filled with a constant int16 value."""
    data = struct.pack(f"<{n_samples}h", *([amplitude] * n_samples))
    return AudioFrame(data=data, sample_rate=sample_rate)


def _silence(n_samples: int = 320, sample_rate: int = 16000) -> AudioFrame:
    return _make_frame(amplitude=0, n_samples=n_samples, sample_rate=sample_rate)


def _speech(
    amplitude: int = 1000,
    n_samples: int = 320,
    sample_rate: int = 16000,
) -> AudioFrame:
    return _make_frame(amplitude=amplitude, n_samples=n_samples, sample_rate=sample_rate)


class TestEnergyDebugLogging:
    def test_logs_summary_after_50_frames(self, caplog: Any) -> None:
        vad = EnergyVADProvider(energy_threshold=300)

        with caplog.at_level(logging.DEBUG, logger="roomkit.voice.pipeline.vad.energy"):
            for _ in range(50):
                vad.process(_silence(), "s1")

        vad_messages = [r.message for r in caplog.records if "VAD: state=" in r.message]
        assert len(vad_messages) == 1
        assert "state=idle" in vad_messages[0]
        assert "is_speech=0/50" in vad_messages[0]

    def test_no_log_before_50_frames(self, caplog: Any) -> None:
        vad = EnergyVADProvider(energy_threshold=300)

        with caplog.at_level(logging.DEBUG, logger="roomkit.voice.pipeline.vad.energy"):
            for _ in range(49):
                vad.process(_silence(), "s1")

        vad_messages = [r.message for r in caplog.records if "VAD: state=" in r.message]
        assert len(vad_messages) == 0

    def test_speech_count_tracked(self, caplog: Any) -> None:
        vad = EnergyVADProvider(
            energy_threshold=300,
            silence_threshold_ms=10000,
            speech_pad_ms=0,
        )

        with caplog.at_level(logging.DEBUG, logger="roomkit.voice.pipeline.vad.energy"):
            # 30 speech frames (amplitude 1000 > threshold 300)
            for _ in range(30):
                vad.process(_speech(amplitude=1000), "s1")
            # 20 silence frames
            for _ in range(20):
                vad.process(_silence(), "s1")

        vad_messages = [r.message for r in caplog.records if "VAD: state=" in r.message]
        assert len(vad_messages) == 1
        assert "is_speech=30/50" in vad_messages[0]

    def test_rms_values_in_summary(self, caplog: Any) -> None:
        vad = EnergyVADProvider(energy_threshold=300)

        with caplog.at_level(logging.DEBUG, logger="roomkit.voice.pipeline.vad.energy"):
            for _ in range(50):
                vad.process(_speech(amplitude=500), "s1")

        vad_messages = [r.message for r in caplog.records if "VAD: state=" in r.message]
        assert len(vad_messages) == 1
        assert "rms_avg=500" in vad_messages[0]
        assert "rms_max=500" in vad_messages[0]

    def test_reset_clears_debug_counters(self, caplog: Any) -> None:
        vad = EnergyVADProvider(energy_threshold=300)

        # Feed 30 frames then reset
        for _ in range(30):
            vad.process(_silence(), "s1")
        vad.reset("s1")

        # Now feed 50 more
        with caplog.at_level(logging.DEBUG, logger="roomkit.voice.pipeline.vad.energy"):
            for _ in range(50):
                vad.process(_silence(), "s1")

        vad_messages = [r.message for r in caplog.records if "VAD: state=" in r.message]
        assert len(vad_messages) == 1
        assert "is_speech=0/50" in vad_messages[0]

    def test_speaking_state_shown(self, caplog: Any) -> None:
        vad = EnergyVADProvider(
            energy_threshold=300,
            silence_threshold_ms=10000,
            speech_pad_ms=0,
        )

        with caplog.at_level(logging.DEBUG, logger="roomkit.voice.pipeline.vad.energy"):
            for _ in range(50):
                vad.process(_speech(amplitude=1000), "s1")

        vad_messages = [r.message for r in caplog.records if "VAD: state=" in r.message]
        assert len(vad_messages) == 1
        assert "state=speaking" in vad_messages[0]

    def test_multiple_summaries(self, caplog: Any) -> None:
        vad = EnergyVADProvider(energy_threshold=300)

        with caplog.at_level(logging.DEBUG, logger="roomkit.voice.pipeline.vad.energy"):
            for _ in range(120):
                vad.process(_silence(), "s1")

        vad_messages = [r.message for r in caplog.records if "VAD: state=" in r.message]
        assert len(vad_messages) == 2
