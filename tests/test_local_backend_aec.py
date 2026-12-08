"""LocalAudioBackend AEC tests.

Covers transport-level AEC reference feeding, rate mismatch resampling,
and the feeds_aec_reference property.

Tests are skipped when sounddevice/numpy are not installed.
"""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

sd = pytest.importorskip("sounddevice")
np = pytest.importorskip("numpy")

from roomkit.voice._device_clock import CAPTURED_AT  # noqa: E402
from roomkit.voice.audio_frame import AudioFrame  # noqa: E402
from roomkit.voice.backends._local_speaker import SpeakerBlock  # noqa: E402
from roomkit.voice.backends.base import VoiceBackend  # noqa: E402
from roomkit.voice.backends.local import LocalAudioBackend  # noqa: E402
from roomkit.voice.pipeline.aec.mock import MockAECProvider  # noqa: E402


class TestFeedsAECReferenceProperty:
    """Tests for VoiceBackend.feeds_aec_reference default and LocalAudioBackend override."""

    def test_abc_defaults_false(self):
        """VoiceBackend subclass without override returns False."""

        class MinimalBackend(VoiceBackend):
            @property
            def name(self):
                return "minimal"

            async def connect(self, room_id, participant_id, channel_id, *, metadata=None):
                pass

            async def disconnect(self, session):
                pass

            async def send_audio(self, session, audio):
                pass

        backend = MinimalBackend()
        assert backend.feeds_aec_reference is False

    def test_local_backend_false_without_aec(self):
        """LocalAudioBackend without AEC returns False."""
        backend = LocalAudioBackend(aec=None)
        assert backend.feeds_aec_reference is False

    def test_local_backend_true_with_aec(self):
        """LocalAudioBackend with AEC returns True."""
        aec = MockAECProvider()
        backend = LocalAudioBackend(aec=aec)
        assert backend.feeds_aec_reference is True


def _feed_played(backend: LocalAudioBackend, pcm: bytearray, stream: str) -> None:
    """The device took a block, and the captured frames bring no reference."""
    backend._aec_active_sessions.add(stream)
    backend._aec_on_block(stream, SpeakerBlock(bytes(pcm), len(pcm), False, False, True))


class TestAECFeedPlayed:
    """Tests for LocalAudioBackend.played blocks: transport-level reference feeding."""

    def test_feed_played_with_rate_mismatch(self):
        """AEC reference resampled when output_rate != input_rate."""
        aec = MockAECProvider()
        backend = LocalAudioBackend(
            input_sample_rate=16000,
            output_sample_rate=24000,
            channels=1,
            block_duration_ms=20,
            aec=aec,
        )

        # Output block size: 24000 * 20/1000 * 1 * 2 = 960 bytes
        output_block = bytearray(b"\x01\x00" * (24000 * 20 // 1000))
        _feed_played(backend, output_block, "s1")

        assert len(aec.reference_frames) == 1
        assert aec.reference_frames[0].sample_rate == 16000

    def test_feed_played_without_rate_mismatch(self):
        """AEC reference fed directly when output_rate == input_rate."""
        aec = MockAECProvider()
        backend = LocalAudioBackend(
            input_sample_rate=16000,
            output_sample_rate=16000,
            channels=1,
            block_duration_ms=20,
            aec=aec,
        )

        # Block size: 16000 * 20/1000 * 1 * 2 = 640 bytes
        block = bytearray(b"\x01\x00" * (16000 * 20 // 1000))
        _feed_played(backend, block, "s1")

        assert len(aec.reference_frames) == 1
        assert aec.reference_frames[0].sample_rate == 16000

    def test_feed_played_accumulates_partial_blocks(self):
        """The reference accumulates data until a full block is available."""
        aec = MockAECProvider()
        backend = LocalAudioBackend(
            input_sample_rate=16000,
            output_sample_rate=16000,
            channels=1,
            block_duration_ms=20,
            aec=aec,
        )

        # Block size = 640 bytes; send less than one block
        _feed_played(backend, bytearray(b"\x01\x00" * 100), "s1")  # 200 bytes
        assert len(aec.reference_frames) == 0

        # Send more to complete the block
        _feed_played(backend, bytearray(b"\x01\x00" * 220), "s1")  # 440 bytes, total 640
        assert len(aec.reference_frames) == 1

    def test_partial_reference_buffers_are_isolated_per_stream(self):
        """A partial Alice block must never be completed with Bob's audio."""
        aec = MockAECProvider()
        backend = LocalAudioBackend(
            input_sample_rate=16000,
            output_sample_rate=16000,
            channels=1,
            block_duration_ms=20,
            aec=aec,
        )

        _feed_played(backend, bytearray(b"\x01\x00" * 100), "alice")
        _feed_played(backend, bytearray(b"\x02\x00" * 220), "bob")

        assert aec.reference_frames == []

        _feed_played(backend, bytearray(b"\x03\x00" * 220), "alice")
        assert aec.reference_streams == ["alice"]


class TestAECDelayAutoConfiguration:
    def test_uses_combined_portaudio_input_and_output_latency(self):
        aec = MagicMock()
        aec.stream_delay_ms = 0
        backend = LocalAudioBackend(aec=aec)
        backend._speaker._stream = SimpleNamespace(latency=0.0181)

        backend._note_input_latency(37.8)

        aec.set_stream_delay_ms.assert_called_once_with(56)

    def test_preserves_explicit_stream_delay(self):
        aec = MagicMock()
        aec.stream_delay_ms = 80
        backend = LocalAudioBackend(aec=aec)
        backend._speaker._stream = SimpleNamespace(latency=0.02)

        backend._note_input_latency(40)

        aec.set_stream_delay_ms.assert_not_called()

    @pytest.mark.parametrize("speaker_opens_first", [True, False])
    def test_a_paired_reference_leaves_no_delay_told(self, speaker_opens_first: bool) -> None:
        """PortAudio's figure counts its buffer: told it, AEC3 lets the start of the
        first answer through (RMK-973)."""
        told = [0]
        aec = MagicMock()
        aec.stream_delay_ms = 0
        aec.set_stream_delay_ms.side_effect = told.append
        backend = LocalAudioBackend(aec=aec)
        frame = AudioFrame(
            data=bytes(640), sample_rate=16000, channels=1, metadata={CAPTURED_AT: 1.0}
        )

        if speaker_opens_first:
            backend._speaker._stream = SimpleNamespace(latency=0.119)
            backend._note_input_latency(20)
            assert told[-1] == 139
            backend._aec_feed_paired(frame, "alice")
        else:
            backend._aec_feed_paired(frame, "alice")
            backend._speaker._stream = SimpleNamespace(latency=0.119)
            backend._note_input_latency(20)

        assert told[-1] == 0

    def test_a_frame_paired_while_the_delay_is_told_leaves_none(self) -> None:
        aec = MagicMock()
        aec.stream_delay_ms = 0
        backend = LocalAudioBackend(aec=aec)
        backend._speaker._stream = SimpleNamespace(latency=0.119)
        frame = AudioFrame(
            data=bytes(640), sample_rate=16000, channels=1, metadata={CAPTURED_AT: 1.0}
        )
        capture = threading.Thread(target=backend._aec_feed_paired, args=(frame, "alice"))
        told = []

        def tell(delay_ms: int) -> None:
            told.append(delay_ms)
            if delay_ms:
                capture.start()
                capture.join(0.05)  # the first frame comes before the call returns

        aec.set_stream_delay_ms.side_effect = tell

        backend._note_input_latency(20)
        capture.join(1)

        assert told == [139, 0]


class TestAECDebugTaps:
    """RMK-552: the backend shows its own AEC to the debug taps, every captured
    frame with the reference fed meanwhile, on the event loop."""

    async def test_every_captured_frame_brings_its_reference(self):
        aec = MockAECProvider()
        backend = LocalAudioBackend(
            input_sample_rate=16000,
            output_sample_rate=16000,
            channels=1,
            block_duration_ms=20,
            aec=aec,
            mute_mic_during_playback=False,
        )
        backend._loop = asyncio.get_running_loop()
        taps: list[tuple[str, bytes]] = []
        unsubscribe = backend.on_aec_tap(lambda session, stage, f: taps.append((stage, f.data)))
        backend.on_audio_received(lambda session, frame: None)
        handle = backend._make_frame_handler(SimpleNamespace(id="s1"))
        frame = AudioFrame(data=b"\x01\x00" * 320, sample_rate=16000, channels=1, sample_width=2)

        handle(frame)  # nothing played yet
        _feed_played(backend, bytearray(b"\x02\x00" * 320), "s1")  # 20 ms played
        handle(frame)
        await asyncio.sleep(0)

        assert taps == [
            ("transport_raw", frame.data),
            ("aec_reference", bytes(640)),
            ("transport_raw", frame.data),
            ("aec_reference", b"\x02\x00" * 320),
        ]
        unsubscribe()
        handle(frame)
        await asyncio.sleep(0)
        assert len(taps) == 4

    def test_no_aec_no_taps(self):
        assert LocalAudioBackend(aec=None).on_aec_tap(lambda *a: None) is None
