"""Tests for AudioBridge — session-to-session audio forwarding."""

from __future__ import annotations

import asyncio
import struct
from collections.abc import Iterator

import numpy as np
import pytest
from benchmarks.media import resample as figures

from roomkit import HookExecution, HookTrigger, RoomKit, VoiceChannel, _clock
from roomkit.models.channel import ChannelBinding
from roomkit.models.enums import ChannelType
from roomkit.recorder.base import MediaRecordingConfig, RoomRecorderBinding
from roomkit.recorder.mock import MockMediaRecorder
from roomkit.voice import MockVADProvider, VADEvent, VADEventType
from roomkit.voice.audio_frame import AudioFrame
from roomkit.voice.backends.mock import MockVoiceBackend
from roomkit.voice.base import AudioChunk, VoiceSession
from roomkit.voice.bridge import AudioBridge, AudioBridgeConfig
from roomkit.voice.pipeline.config import AudioFormat, AudioPipelineConfig, AudioPipelineContract
from roomkit.voice.pipeline.mixer.base import MixerProvider
from roomkit.voice.pipeline.mixer.python import PythonMixerProvider
from roomkit.voice.stt import MockSTTProvider
from tests.conference.test_conference_realtime import until
from tests.conformance._clock import VirtualClock


class TestAudioBridge:
    """Core AudioBridge tests."""

    async def test_two_party_forward(self) -> None:
        """Audio from session A is forwarded to session B and vice versa."""
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        s1 = await backend.connect("room-1", "user-1", "voice")
        s2 = await backend.connect("room-1", "user-2", "voice")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)

        frame_a = AudioFrame(data=b"\x01\x02" * 160, sample_rate=16000)
        bridge.forward(s1, frame_a)

        # s2 should have received the audio
        assert len(backend.sent_audio) == 1
        assert backend.sent_audio[0][0] == s2.id
        assert backend.sent_audio[0][1] == frame_a.data

    async def test_bidirectional_forward(self) -> None:
        """Audio flows both ways."""
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        s1 = await backend.connect("room-1", "user-1", "voice")
        s2 = await backend.connect("room-1", "user-2", "voice")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)

        frame_a = AudioFrame(data=b"\x01" * 320, sample_rate=16000)
        frame_b = AudioFrame(data=b"\x02" * 320, sample_rate=16000)

        bridge.forward(s1, frame_a)
        bridge.forward(s2, frame_b)

        assert len(backend.sent_audio) == 2
        # First forward: s1 -> s2
        assert backend.sent_audio[0][0] == s2.id
        assert backend.sent_audio[0][1] == frame_a.data
        # Second forward: s2 -> s1
        assert backend.sent_audio[1][0] == s1.id
        assert backend.sent_audio[1][1] == frame_b.data

    async def test_no_forward_to_self(self) -> None:
        """Audio from a session is never forwarded back to itself."""
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        s1 = await backend.connect("room-1", "user-1", "voice")
        s2 = await backend.connect("room-1", "user-2", "voice")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)

        frame = AudioFrame(data=b"\x01" * 320, sample_rate=16000)
        bridge.forward(s1, frame)

        for sid, _ in backend.sent_audio:
            assert sid != s1.id

    async def test_single_session_no_forward(self) -> None:
        """No forwarding when only one session in the room."""
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        s1 = await backend.connect("room-1", "user-1", "voice")
        bridge.add_session(s1, "room-1", backend)

        frame = AudioFrame(data=b"\x01" * 320, sample_rate=16000)
        bridge.forward(s1, frame)

        assert len(backend.sent_audio) == 0

    async def test_remove_session(self) -> None:
        """Removing a session stops forwarding to it."""
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        s1 = await backend.connect("room-1", "user-1", "voice")
        s2 = await backend.connect("room-1", "user-2", "voice")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)
        bridge.remove_session(s2.id)

        frame = AudioFrame(data=b"\x01" * 320, sample_rate=16000)
        bridge.forward(s1, frame)

        assert len(backend.sent_audio) == 0

    async def test_separate_rooms(self) -> None:
        """Sessions in different rooms don't hear each other."""
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        s1 = await backend.connect("room-1", "user-1", "voice")
        s2 = await backend.connect("room-2", "user-2", "voice")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-2", backend)

        frame = AudioFrame(data=b"\x01" * 320, sample_rate=16000)
        bridge.forward(s1, frame)

        assert len(backend.sent_audio) == 0

    async def test_max_participants(self) -> None:
        """Exceeding max_participants raises RuntimeError."""
        backend = MockVoiceBackend()
        bridge = AudioBridge(AudioBridgeConfig(max_participants=2))

        s1 = await backend.connect("room-1", "user-1", "voice")
        s2 = await backend.connect("room-1", "user-2", "voice")
        s3 = await backend.connect("room-1", "user-3", "voice")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)

        with pytest.raises(RuntimeError, match="max bridge participants"):
            bridge.add_session(s3, "room-1", backend)

    async def test_get_participant_count(self) -> None:
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        assert bridge.get_participant_count("room-1") == 0

        s1 = await backend.connect("room-1", "user-1", "voice")
        bridge.add_session(s1, "room-1", backend)
        assert bridge.get_participant_count("room-1") == 1

        s2 = await backend.connect("room-1", "user-2", "voice")
        bridge.add_session(s2, "room-1", backend)
        assert bridge.get_participant_count("room-1") == 2

        bridge.remove_session(s1.id)
        assert bridge.get_participant_count("room-1") == 1

    async def test_close(self) -> None:
        """close() removes all sessions."""
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        s1 = await backend.connect("room-1", "user-1", "voice")
        s2 = await backend.connect("room-1", "user-2", "voice")
        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)

        bridge.close()

        assert bridge.get_participant_count("room-1") == 0
        # Forwarding after close is a no-op
        frame = AudioFrame(data=b"\x01" * 320, sample_rate=16000)
        bridge.forward(s1, frame)
        assert len(backend.sent_audio) == 0

    async def test_add_same_session_twice(self) -> None:
        """Adding the same session twice is idempotent."""
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        s1 = await backend.connect("room-1", "user-1", "voice")
        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s1, "room-1", backend)

        assert bridge.get_participant_count("room-1") == 1

    async def test_three_party_forward(self) -> None:
        """With 3 sessions, audio is forwarded to the other two."""
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        s1 = await backend.connect("room-1", "user-1", "voice")
        s2 = await backend.connect("room-1", "user-2", "voice")
        s3 = await backend.connect("room-1", "user-3", "voice")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)
        bridge.add_session(s3, "room-1", backend)

        frame = AudioFrame(data=b"\x01" * 320, sample_rate=16000)
        bridge.forward(s1, frame)

        assert len(backend.sent_audio) == 2
        target_ids = {sid for sid, _ in backend.sent_audio}
        assert target_ids == {s2.id, s3.id}

    async def test_remove_unknown_session(self) -> None:
        """Removing an unknown session is a no-op."""
        bridge = AudioBridge()
        bridge.remove_session("unknown")  # Should not raise

    async def test_forward_unknown_session(self) -> None:
        """Forwarding from an unknown session is a no-op."""
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        s1 = await backend.connect("room-1", "user-1", "voice")
        frame = AudioFrame(data=b"\x01" * 320, sample_rate=16000)
        bridge.forward(s1, frame)  # Not registered — should not raise

        assert len(backend.sent_audio) == 0

    async def test_frame_filter_blocks(self) -> None:
        """Frame filter returning None drops the frame."""
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        s1 = await backend.connect("room-1", "user-1", "voice")
        s2 = await backend.connect("room-1", "user-2", "voice")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)

        # Block all frames
        bridge.set_frame_filter(lambda session, frame: None)

        frame = AudioFrame(data=b"\x01" * 320, sample_rate=16000)
        bridge.forward(s1, frame)

        assert len(backend.sent_audio) == 0

    async def test_frame_filter_modifies(self) -> None:
        """Frame filter can modify the frame before forwarding."""
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        s1 = await backend.connect("room-1", "user-1", "voice")
        s2 = await backend.connect("room-1", "user-2", "voice")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)

        # Replace data with silence
        silence = b"\x00" * 320

        def replace_with_silence(session, frame):
            return AudioFrame(data=silence, sample_rate=frame.sample_rate)

        bridge.set_frame_filter(replace_with_silence)

        frame = AudioFrame(data=b"\x01" * 320, sample_rate=16000)
        bridge.forward(s1, frame)

        assert len(backend.sent_audio) == 1
        assert backend.sent_audio[0][1] == silence

    async def test_frame_filter_passthrough(self) -> None:
        """Frame filter returning the frame passes it through."""
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        s1 = await backend.connect("room-1", "user-1", "voice")
        s2 = await backend.connect("room-1", "user-2", "voice")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)

        bridge.set_frame_filter(lambda session, frame: frame)

        frame = AudioFrame(data=b"\x01" * 320, sample_rate=16000)
        bridge.forward(s1, frame)

        assert len(backend.sent_audio) == 1
        assert backend.sent_audio[0][1] == frame.data

    async def test_frame_filter_remove(self) -> None:
        """Setting filter to None removes it."""
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        s1 = await backend.connect("room-1", "user-1", "voice")
        s2 = await backend.connect("room-1", "user-2", "voice")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)

        bridge.set_frame_filter(lambda session, frame: None)
        bridge.set_frame_filter(None)  # Remove filter

        frame = AudioFrame(data=b"\x01" * 320, sample_rate=16000)
        bridge.forward(s1, frame)

        assert len(backend.sent_audio) == 1

    async def test_frame_processor(self) -> None:
        """Frame processor transforms audio before sending to each target."""
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        s1 = await backend.connect("room-1", "user-1", "voice")
        s2 = await backend.connect("room-1", "user-2", "voice")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)

        processed_data = b"\xaa" * 320
        processed_targets: list[str] = []

        def processor(target_session, frame):
            processed_targets.append(target_session.id)
            return AudioChunk(data=processed_data, sample_rate=16000, channels=1)

        bridge.set_frame_processor(processor)

        frame = AudioFrame(data=b"\x01" * 320, sample_rate=16000)
        bridge.forward(s1, frame)

        assert len(backend.sent_audio) == 1
        assert backend.sent_audio[0][0] == s2.id
        assert backend.sent_audio[0][1] == processed_data
        assert processed_targets == [s2.id]

    async def test_frame_processor_per_target(self) -> None:
        """Frame processor is called once per target session."""
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        s1 = await backend.connect("room-1", "user-1", "voice")
        s2 = await backend.connect("room-1", "user-2", "voice")
        s3 = await backend.connect("room-1", "user-3", "voice")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)
        bridge.add_session(s3, "room-1", backend)

        call_count = 0

        def processor(target_session, frame):
            nonlocal call_count
            call_count += 1
            return AudioChunk(data=frame.data, sample_rate=16000, channels=1)

        bridge.set_frame_processor(processor)

        frame = AudioFrame(data=b"\x01" * 320, sample_rate=16000)
        bridge.forward(s1, frame)

        assert call_count == 2  # s2 and s3

    async def test_filter_and_processor_combined(self) -> None:
        """Filter runs before processor — blocked frames skip processor."""
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        s1 = await backend.connect("room-1", "user-1", "voice")
        s2 = await backend.connect("room-1", "user-2", "voice")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)

        processor_called = False

        def processor(target_session, frame):
            nonlocal processor_called
            processor_called = True
            return AudioChunk(data=frame.data, sample_rate=16000, channels=1)

        bridge.set_frame_filter(lambda session, frame: None)
        bridge.set_frame_processor(processor)

        frame = AudioFrame(data=b"\x01" * 320, sample_rate=16000)
        bridge.forward(s1, frame)

        assert len(backend.sent_audio) == 0
        assert not processor_called


class TestVoiceChannelBridge:
    """Test VoiceChannel bridge integration."""

    async def test_bridge_true_creates_bridge(self) -> None:
        from roomkit import VoiceChannel

        channel = VoiceChannel("voice", bridge=True)
        assert channel._bridge is not None
        assert isinstance(channel._bridge, AudioBridge)

    async def test_bridge_config_creates_bridge(self) -> None:
        from roomkit import VoiceChannel

        config = AudioBridgeConfig(max_participants=5)
        channel = VoiceChannel("voice", bridge=config)
        assert channel._bridge is not None
        assert channel._bridge.config.max_participants == 5

    async def test_bridge_none_by_default(self) -> None:
        from roomkit import VoiceChannel

        channel = VoiceChannel("voice")
        assert channel._bridge is None

    async def test_bind_registers_with_bridge(self) -> None:
        from roomkit import VoiceChannel
        from roomkit.models.channel import ChannelBinding
        from roomkit.models.enums import ChannelType

        backend = MockVoiceBackend()
        channel = VoiceChannel("voice", backend=backend, bridge=True)

        s1 = await backend.connect("room-1", "user-1", "voice")
        binding = ChannelBinding(
            room_id="room-1",
            channel_id="voice",
            channel_type=ChannelType.VOICE,
        )
        channel.bind_session(s1, "room-1", binding)

        assert channel._bridge is not None
        assert channel._bridge.get_participant_count("room-1") == 1

    async def test_unbind_unregisters_from_bridge(self) -> None:
        from roomkit import VoiceChannel
        from roomkit.models.channel import ChannelBinding
        from roomkit.models.enums import ChannelType

        backend = MockVoiceBackend()
        channel = VoiceChannel("voice", backend=backend, bridge=True)

        s1 = await backend.connect("room-1", "user-1", "voice")
        binding = ChannelBinding(
            room_id="room-1",
            channel_id="voice",
            channel_type=ChannelType.VOICE,
        )
        channel.bind_session(s1, "room-1", binding)
        channel.unbind_session(s1)

        assert channel._bridge is not None
        assert channel._bridge.get_participant_count("room-1") == 0

    async def test_bridge_forwards_audio_between_sessions(self) -> None:
        """End-to-end: audio from session A reaches session B via bridge."""
        from roomkit import VoiceChannel
        from roomkit.models.channel import ChannelBinding
        from roomkit.models.enums import ChannelType

        backend = MockVoiceBackend()
        channel = VoiceChannel("voice", backend=backend, bridge=True)

        s1 = await backend.connect("room-1", "user-1", "voice")
        s2 = await backend.connect("room-1", "user-2", "voice")
        binding = ChannelBinding(
            room_id="room-1",
            channel_id="voice",
            channel_type=ChannelType.VOICE,
        )

        channel.bind_session(s1, "room-1", binding)
        channel.bind_session(s2, "room-1", binding)

        # Simulate inbound audio from s1
        frame = AudioFrame(data=b"\x01\x02" * 160, sample_rate=16000)
        await backend.simulate_audio_received(s1, frame)

        # The bridge should have forwarded to s2 via send_audio_sync
        forwarded = [(sid, data) for sid, data in backend.sent_audio if sid == s2.id]
        assert len(forwarded) >= 1
        assert forwarded[0][1] == frame.data

    async def test_close_cleans_up_bridge(self) -> None:
        from roomkit import VoiceChannel

        backend = MockVoiceBackend()
        channel = VoiceChannel("voice", backend=backend, bridge=True)

        s1 = await backend.connect("room-1", "user-1", "voice")
        from roomkit.models.channel import ChannelBinding
        from roomkit.models.enums import ChannelType

        binding = ChannelBinding(
            room_id="room-1",
            channel_id="voice",
            channel_type=ChannelType.VOICE,
        )
        channel.bind_session(s1, "room-1", binding)

        await channel.close()

        assert channel._bridge is not None
        assert channel._bridge.get_participant_count("room-1") == 0

    async def test_set_bridge_filter_mutes_session(self) -> None:
        """set_bridge_filter can mute a specific session."""
        from roomkit import VoiceChannel
        from roomkit.models.channel import ChannelBinding
        from roomkit.models.enums import ChannelType

        backend = MockVoiceBackend()
        channel = VoiceChannel("voice", backend=backend, bridge=True)

        s1 = await backend.connect("room-1", "user-1", "voice")
        s2 = await backend.connect("room-1", "user-2", "voice")
        binding = ChannelBinding(
            room_id="room-1",
            channel_id="voice",
            channel_type=ChannelType.VOICE,
        )
        channel.bind_session(s1, "room-1", binding)
        channel.bind_session(s2, "room-1", binding)

        # Mute s1 via bridge filter
        channel.set_bridge_filter(lambda session, frame: None if session.id == s1.id else frame)

        # Audio from s1 should be blocked
        frame = AudioFrame(data=b"\x01\x02" * 160, sample_rate=16000)
        await backend.simulate_audio_received(s1, frame)
        blocked = [(sid, data) for sid, data in backend.sent_audio if sid == s2.id]
        assert len(blocked) == 0

        # Audio from s2 should pass through
        backend.sent_audio.clear()
        await backend.simulate_audio_received(s2, frame)
        forwarded = [(sid, data) for sid, data in backend.sent_audio if sid == s1.id]
        assert len(forwarded) >= 1

    async def test_bridge_outbound_pipeline_processes_frames(self) -> None:
        """Bridged audio passes through the outbound pipeline (recorder tap)."""
        from roomkit import VoiceChannel
        from roomkit.models.channel import ChannelBinding
        from roomkit.models.enums import ChannelType
        from roomkit.voice.pipeline.config import AudioPipelineConfig
        from roomkit.voice.pipeline.recorder.base import RecordingConfig
        from roomkit.voice.pipeline.recorder.mock import MockAudioRecorder

        recorder = MockAudioRecorder()
        pipeline = AudioPipelineConfig(
            recorder=recorder,
            recording_config=RecordingConfig(),
        )
        backend = MockVoiceBackend()
        channel = VoiceChannel(
            "voice",
            backend=backend,
            bridge=True,
            pipeline=pipeline,
        )

        s1 = await backend.connect("room-1", "user-1", "voice")
        s2 = await backend.connect("room-1", "user-2", "voice")
        binding = ChannelBinding(
            room_id="room-1",
            channel_id="voice",
            channel_type=ChannelType.VOICE,
        )
        channel.bind_session(s1, "room-1", binding)
        channel.bind_session(s2, "room-1", binding)

        # Both sessions should have recording started via on_session_active
        assert len(recorder.started) == 2

        # Simulate inbound audio from s1
        frame = AudioFrame(data=b"\x01\x02" * 160, sample_rate=16000)
        await backend.simulate_audio_received(s1, frame)

        # Audio should reach s2
        forwarded = [(sid, data) for sid, data in backend.sent_audio if sid == s2.id]
        assert len(forwarded) >= 1

        # Inbound pipeline tapped s1's recording (recorder sees inbound frame)
        assert len(recorder.inbound_frames) >= 1

        # Outbound pipeline tapped s2's recording (bridge forwarded through
        # process_outbound which calls recorder.tap_outbound for target session)
        assert len(recorder.outbound_frames) >= 1
        # The outbound tap should be for s2's recording handle, not s1's
        s2_rec_handle_id = "rec_2"  # second session started = rec_2
        outbound_for_s2 = [
            (hid, f) for hid, f in recorder.outbound_frames if hid == s2_rec_handle_id
        ]
        assert len(outbound_for_s2) >= 1

    async def test_set_bridge_filter_on_no_bridge(self) -> None:
        """set_bridge_filter is a no-op when bridge is not configured."""
        from roomkit import VoiceChannel

        channel = VoiceChannel("voice")
        channel.set_bridge_filter(lambda s, f: f)  # Should not raise


# ======================================================================
# Helper: create int16 PCM frames with known sample values
# ======================================================================


async def _until(predicate: object, timeout: float = 5.0) -> None:
    """Until *predicate* holds."""
    async with asyncio.timeout(timeout):
        while not predicate():  # type: ignore[operator]
            await asyncio.sleep(0.01)


async def _decided(decisions: list) -> None:
    """Until the BEFORE_BRIDGE_AUDIO hook decided, then a few loop turns: a
    frame it let through would be forwarded by then."""
    await _until(lambda: bool(decisions))
    for _ in range(5):
        await asyncio.sleep(0)


def _make_frame(
    samples: list[int],
    sample_rate: int = 16000,
    channels: int = 1,
    sample_width: int = 2,
) -> AudioFrame:
    """Create an AudioFrame from a list of int16 sample values."""
    data = struct.pack(f"<{len(samples)}h", *samples)
    return AudioFrame(
        data=data,
        sample_rate=sample_rate,
        channels=channels,
        sample_width=sample_width,
    )


def _decode_frame(frame: AudioFrame) -> list[int]:
    """Decode an AudioFrame to a list of int16 sample values."""
    count = len(frame.data) // 2
    return list(struct.unpack(f"<{count}h", frame.data))


def _get_mixer_providers():
    """Return all available mixer providers for parametrized tests."""
    providers = [PythonMixerProvider()]
    try:
        from roomkit.voice.pipeline.mixer.numpy import NumpyMixerProvider

        providers.append(NumpyMixerProvider())
    except ImportError:
        pass
    return providers


_MIXERS = _get_mixer_providers()
_MIXER_IDS = [m.name for m in _MIXERS]


class TestMixerProviders:
    """Unit tests for MixerProvider implementations (Python + NumPy)."""

    @pytest.mark.parametrize("mixer", _MIXERS, ids=_MIXER_IDS)
    def test_single_frame_passthrough(self, mixer) -> None:
        """Single frame is returned unchanged."""
        frame = _make_frame([100, -200, 300])
        result = mixer.mix([frame])
        assert result is frame

    @pytest.mark.parametrize("mixer", _MIXERS, ids=_MIXER_IDS)
    def test_two_frame_sum(self, mixer) -> None:
        """Two frames are summed sample-by-sample (no scaling)."""
        f1 = _make_frame([1000, -2000, 3000])
        f2 = _make_frame([500, 1000, -1000])
        result = mixer.mix([f1, f2])
        samples = _decode_frame(result)
        assert samples == [1500, -1000, 2000]

    @pytest.mark.parametrize("mixer", _MIXERS, ids=_MIXER_IDS)
    def test_two_frame_clipping(self, mixer) -> None:
        """Two-frame sum clips to int16 range."""
        f1 = _make_frame([30000, -30000])
        f2 = _make_frame([10000, -10000])
        result = mixer.mix([f1, f2])
        samples = _decode_frame(result)
        assert samples == [32767, -32768]

    @pytest.mark.parametrize("mixer", _MIXERS, ids=_MIXER_IDS)
    def test_three_frame_average(self, mixer) -> None:
        """Three+ frames are averaged (divided by n)."""
        f1 = _make_frame([3000, -6000])
        f2 = _make_frame([6000, -3000])
        f3 = _make_frame([9000, 0])
        result = mixer.mix([f1, f2, f3])
        samples = _decode_frame(result)
        assert samples == [6000, -3000]

    @pytest.mark.parametrize("mixer", _MIXERS, ids=_MIXER_IDS)
    def test_different_lengths_uses_shortest(self, mixer) -> None:
        """When frames differ in length, result uses shortest."""
        f1 = _make_frame([100, 200, 300])
        f2 = _make_frame([100, 200])
        result = mixer.mix([f1, f2])
        samples = _decode_frame(result)
        assert len(samples) == 2
        assert samples == [200, 400]

    @pytest.mark.parametrize("mixer", _MIXERS, ids=_MIXER_IDS)
    def test_preserves_metadata(self, mixer) -> None:
        """Result preserves sample_rate, channels, sample_width from first frame."""
        f1 = _make_frame([100], sample_rate=8000, channels=1, sample_width=2)
        f2 = _make_frame([200], sample_rate=8000, channels=1, sample_width=2)
        result = mixer.mix([f1, f2])
        assert result.sample_rate == 8000
        assert result.channels == 1
        assert result.sample_width == 2

    @pytest.mark.parametrize("mixer", _MIXERS, ids=_MIXER_IDS)
    def test_silence_mix(self, mixer) -> None:
        """Mixing with silence (all zeros) returns the non-silent frame's values."""
        f1 = _make_frame([1000, -500])
        f2 = _make_frame([0, 0])
        result = mixer.mix([f1, f2])
        samples = _decode_frame(result)
        assert samples == [1000, -500]


@pytest.fixture
def mixing_clock() -> Iterator[VirtualClock]:
    """The bridge's mixing windows on a clock the test moves (RMK-2051).

    Started at 8,400,000 s, where a float second no longer resolves a
    nanosecond: window deadlines counted in float seconds fell due a
    nanosecond past their window there, the third one first (RMK-2411)."""
    clock = VirtualClock(start_ns=8_400_000_000_000_000)
    with _clock.installed(clock):
        yield clock


class _StallingClock(VirtualClock):
    """A virtual clock whose loop can stall: time passes and no wait ends,
    until the next advance ends the overdue ones, late."""

    def stall(self, ms: float) -> None:
        self._now_ns += round(ms * 1_000_000)


async def _mixing_room(
    participants: int, mixer: MixerProvider | None = None
) -> tuple[MockVoiceBackend, AudioBridge, list[VoiceSession]]:
    backend = MockVoiceBackend()
    bridge = AudioBridge(AudioBridgeConfig(mixing_strategy="mix", mixer=mixer))
    sessions = []
    for i in range(participants):
        session = await backend.connect("room-1", f"user-{i}", "voice")
        bridge.add_session(session, "room-1", backend)
        sessions.append(session)
    return backend, bridge, sessions


async def _past_a_mixing_window(clock: VirtualClock, ms: float = 20) -> None:
    """*ms* on the bridge's clock (one 20 ms mixing window), once its wait pends."""
    for _ in range(100):
        if clock.pending():
            break
        await asyncio.sleep(0)
    await clock.advance(ms)


def _heard(backend: MockVoiceBackend, listener: VoiceSession) -> list[tuple[int, int]]:
    """(samples, first sample) of each chunk *listener* was sent."""
    return [
        (len(data) // 2, struct.unpack_from("<h", data)[0])
        for sid, data in backend.sent_audio
        if sid == listener.id
    ]


class TestNPartyMixing:
    """Integration tests for N-party mixing strategy."""

    async def test_three_party_mix_each_hears_others(self, mixing_clock: VirtualClock) -> None:
        """3-party mix: each participant hears a mix of the others who sent."""
        backend, bridge, (s1, s2, s3) = await _mixing_room(3)

        bridge.forward(s1, _make_frame([1000] * 10))
        bridge.forward(s2, _make_frame([2000] * 10))
        await _past_a_mixing_window(mixing_clock)
        bridge.close()

        assert _heard(backend, s1) == [(10, 2000)]
        assert _heard(backend, s2) == [(10, 1000)]
        assert _heard(backend, s3) == [(10, 3000)]  # summed, two sources

    async def test_mix_no_self_audio(self, mixing_clock: VirtualClock) -> None:
        """A participant never hears their own audio in the mix."""
        backend, bridge, (s1, s2) = await _mixing_room(2)

        bridge.forward(s1, _make_frame([5000] * 10))
        await _past_a_mixing_window(mixing_clock)
        bridge.close()

        assert _heard(backend, s1) == []
        assert _heard(backend, s2) == [(10, 5000)]

    async def test_mix_single_session_no_send(self, mixing_clock: VirtualClock) -> None:
        """With only one session, nothing is sent."""
        backend, bridge, (s1,) = await _mixing_room(1)

        bridge.forward(s1, _make_frame([1000] * 10))
        await _past_a_mixing_window(mixing_clock)
        bridge.close()

        assert backend.sent_audio == []

    async def test_mix_filter_applies(self, mixing_clock: VirtualClock) -> None:
        """Frame filter applies before mix storage."""
        backend, bridge, (s1, _) = await _mixing_room(2)
        bridge.set_frame_filter(lambda session, frame: None if session.id == s1.id else frame)

        bridge.forward(s1, _make_frame([1000] * 10))
        await _past_a_mixing_window(mixing_clock)
        bridge.close()

        assert backend.sent_audio == []

    @pytest.mark.parametrize("leaving", ["source", "listener"])
    async def test_mix_remove_session_cleans_buffer(
        self, leaving: str, mixing_clock: VirtualClock
    ) -> None:
        """A session that leaves takes what the room held of its audio, and
        for it: back in the bridge, it hears nothing sent before it left."""
        backend, bridge, (s1, s2, s3) = await _mixing_room(3)
        bridge.forward(s1, _make_frame([1000] * 10))

        if leaving == "source":
            bridge.remove_session(s1.id)
            bridge.forward(s3, _make_frame([3000] * 10))
        else:
            bridge.remove_session(s3.id)
            bridge.add_session(s3, "room-1", backend)
        await _past_a_mixing_window(mixing_clock)
        bridge.close()

        if leaving == "source":
            assert _heard(backend, s2) == [(10, 3000)]
        else:
            assert _heard(backend, s2) == [(10, 1000)]
            assert _heard(backend, s3) == []

    async def test_mix_processor_applied(self, mixing_clock: VirtualClock) -> None:
        """Frame processor runs on mixed output before sending."""
        backend, bridge, (s1, _) = await _mixing_room(2)
        processed_data = b"\xbb" * 20

        def processor(target_session, frame):
            return AudioChunk(data=processed_data, sample_rate=16000, channels=1)

        bridge.set_frame_processor(processor)

        bridge.forward(s1, _make_frame([1000] * 10))
        await _past_a_mixing_window(mixing_clock)
        bridge.close()

        assert [data for _, data in backend.sent_audio] == [processed_data]

    async def test_a_quiet_source_is_silence_after_its_frame(
        self, mixing_clock: VirtualClock
    ) -> None:
        """A sends one frame, then nothing, while B goes on: from the next
        window, C hears B alone. A frame counts for its own duration; it is
        not mixed again in every window (RFC §12.7.5, RMK-2051)."""
        backend, bridge, (a, b, c) = await _mixing_room(3)

        bridge.forward(a, _make_frame([1000] * 10))
        for _ in range(3):
            bridge.forward(b, _make_frame([100] * 10))
            await _past_a_mixing_window(mixing_clock)
        bridge.close()

        assert _heard(backend, c) == [(10, 1100), (10, 100), (10, 100)]
        assert _heard(backend, a) == [(10, 100)] * 3

    async def test_a_mix_of_silence_alone_is_not_sent(self, mixing_clock: VirtualClock) -> None:
        """Every session sends zeros, then nobody sends: no mix is sent until
        one carries audio (RFC §12.7.5, RMK-2051)."""
        backend, bridge, (a, b, c) = await _mixing_room(3)

        for session in (a, b, c):
            bridge.forward(session, _make_frame([0] * 10))
        await _past_a_mixing_window(mixing_clock)
        await _past_a_mixing_window(mixing_clock)
        assert backend.sent_audio == []

        bridge.forward(a, _make_frame([1000] * 10))
        await _past_a_mixing_window(mixing_clock)
        bridge.close()

        assert [_heard(backend, s) for s in (a, b, c)] == [[], [(10, 1000)], [(10, 1000)]]

    async def test_a_source_that_sent_less_than_the_others_is_silence_for_the_rest(
        self, mixing_clock: VirtualClock
    ) -> None:
        """A window lasts as long as the most a source sent in it: a shorter
        contribution is padded with silence, not cut to the shortest."""
        backend, bridge, (a, b, c) = await _mixing_room(3)

        bridge.forward(a, _make_frame([1000] * 10))
        bridge.forward(b, _make_frame([100] * 4))
        await _past_a_mixing_window(mixing_clock)
        bridge.close()

        [(_, heard)] = [(sid, data) for sid, data in backend.sent_audio if sid == c.id]
        assert struct.unpack("<10h", heard) == (1100,) * 4 + (1000,) * 6

    async def test_after_a_quiet_spell_the_next_frame_is_mixed(
        self, mixing_clock: VirtualClock
    ) -> None:
        """A room quiet for 5 s stops its mixing clock, and the next frame
        starts it again: a quiet room costs no timer, and loses no audio."""
        backend, bridge, (a, b) = await _mixing_room(2)
        bridge.forward(a, _make_frame([1000] * 10))
        await _past_a_mixing_window(mixing_clock, ms=5100)
        for _ in range(5):
            await asyncio.sleep(0)
        assert mixing_clock.pending() == 0

        bridge.forward(a, _make_frame([2000] * 10))
        await _past_a_mixing_window(mixing_clock)
        bridge.close()

        assert _heard(backend, b) == [(10, 1000), (10, 2000)]

    @pytest.mark.parametrize("ending", ["close", "last session leaves", "last session moves"])
    async def test_a_mixing_room_that_ends_stops_its_clock(
        self, ending: str, mixing_clock: VirtualClock
    ) -> None:
        backend, bridge, (a, b) = await _mixing_room(2)
        bridge.forward(a, _make_frame([1000] * 10))
        await _past_a_mixing_window(mixing_clock)
        assert mixing_clock.pending() == 1

        if ending == "close":
            bridge.close()
        else:
            bridge.remove_session(a.id)
            if ending == "last session moves":
                bridge.add_session(b, "room-2", backend)
            else:
                bridge.remove_session(b.id)
        for _ in range(5):
            await asyncio.sleep(0)

        assert mixing_clock.pending() == 0

    async def test_a_frame_forwarded_from_another_thread_is_mixed(
        self, mixing_clock: VirtualClock
    ) -> None:
        """forward() may run on an audio thread (RFC §12.7.2): the room's
        clock starts on the loop the sessions were added on, and again from
        a thread after a quiet spell stopped it."""
        backend, bridge, (a, b) = await _mixing_room(2)

        await asyncio.to_thread(bridge.forward, a, _make_frame([1000] * 10))
        await _past_a_mixing_window(mixing_clock)
        await _past_a_mixing_window(mixing_clock, ms=5100)
        await asyncio.to_thread(bridge.forward, a, _make_frame([2000] * 10))
        await _past_a_mixing_window(mixing_clock)
        bridge.close()

        assert _heard(backend, b) == [(10, 1000), (10, 2000)]

    @pytest.mark.parametrize(
        ("frames", "heard"),
        [
            # Eight 20 ms frames in one window: the 100 ms bound keeps the last five.
            ([[v] * 320 for v in range(1, 9)], [(320, v) for v in range(4, 9)]),
            # One 120 ms frame (ptime 120): held whole, past the bound.
            ([[7] * 1920], [(320, 7)] * 6),
        ],
        ids=["burst", "long-frame"],
    )
    async def test_a_leg_holds_100_ms_ahead_of_the_mix_but_a_frame_whole(
        self, frames: list[list[int]], heard: list[tuple[int, int]], mixing_clock: VirtualClock
    ) -> None:
        backend, bridge, (a, b) = await _mixing_room(2)

        for samples in frames:
            bridge.forward(a, _make_frame(samples))
        for _ in range(8):
            await _past_a_mixing_window(mixing_clock)
        bridge.close()

        assert _heard(backend, b) == heard

    async def test_a_backlog_that_lasts_is_cut_back_to_one_window(
        self, mixing_clock: VirtualClock
    ) -> None:
        """A stalled loop leaves a leg two windows behind; the windows take
        one each while one arrives each: after half a second the backlog goes
        in one cut, and the listener hears the talker with a window of slack
        again rather than two for the rest of the call."""
        backend, bridge, (a, b) = await _mixing_room(2)

        for value in (1, 2):
            bridge.forward(a, _make_frame([value] * 320))
        for value in range(3, 33):
            bridge.forward(a, _make_frame([value] * 320))
            await _past_a_mixing_window(mixing_clock)
        bridge.close()

        heard = [first for _, first in _heard(backend, b)]
        assert heard == [*range(1, 26), *range(27, 32)]

    async def test_a_stalled_loop_restarts_the_mixing_clock_rather_than_catch_up(self) -> None:
        """The loop stalls 100 ms while frames arrive: the clock, woken late,
        sends one mix, then one a window, not the windows it missed at once."""
        clock = _StallingClock()
        with _clock.installed(clock):
            backend, bridge, (a, b) = await _mixing_room(2)
            bridge.forward(a, _make_frame([1] * 320))
            await _past_a_mixing_window(clock)
            for value in range(2, 7):
                bridge.forward(a, _make_frame([value] * 320))
            clock.stall(100)
            await clock.advance(0)
            on_waking = [first for _, first in _heard(backend, b)]
            await clock.advance(20)
            bridge.close()

        assert on_waking == [1, 2]
        assert [first for _, first in _heard(backend, b)] == [1, 2, 3]

    async def test_a_mixing_channel_sends_each_listener_one_mix_per_window(
        self, mixing_clock: VirtualClock
    ) -> None:
        """End to end through a VoiceChannel: three callers speak in a
        window, then one goes on alone; each hears one mix per window, and
        the others' audio is not heard again (RFC §12.7.5, RMK-2051)."""
        backend = MockVoiceBackend()
        channel = VoiceChannel(
            "voice", backend=backend, bridge=AudioBridgeConfig(mixing_strategy="mix")
        )
        binding = ChannelBinding(
            room_id="room-1", channel_id="voice", channel_type=ChannelType.VOICE
        )
        a, b, c = [await backend.connect("room-1", f"user-{i}", "voice") for i in range(3)]
        for session in (a, b, c):
            channel.bind_session(session, "room-1", binding)

        for session, value in ((a, 1000), (b, 100), (c, 10)):
            await backend.simulate_audio_received(session, _make_frame([value] * 320))
        await _past_a_mixing_window(mixing_clock)
        await backend.simulate_audio_received(b, _make_frame([100] * 320))
        await _past_a_mixing_window(mixing_clock)
        await channel.close()

        assert _heard(backend, a) == [(320, 110), (320, 100)]
        assert _heard(backend, c) == [(320, 1100), (320, 100)]


class TestCrossRateResampling:
    """Tests for cross-rate resampling in the bridge."""

    async def test_resample_when_rates_differ(self) -> None:
        """Bridge resamples audio when source and target rates differ."""
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        # s1 at 16kHz, s2 at 8kHz
        s1 = await backend.connect("room-1", "user-1", "voice")
        s1.metadata["input_sample_rate"] = 16000
        s2 = await backend.connect("room-1", "user-2", "voice")
        s2.metadata["input_sample_rate"] = 8000

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)

        # s1 sends 16kHz audio (160 samples = 10ms)
        frame_16k = _make_frame([1000] * 160, sample_rate=16000)
        bridge.forward(s1, frame_16k)

        # s2 should receive audio resampled to 8kHz (80 samples = 10ms)
        assert len(backend.sent_audio) == 1
        sent_data = backend.sent_audio[0][1]
        # 8kHz, 10ms = 80 samples = 160 bytes
        assert len(sent_data) == 160

    async def test_same_rate_no_resample(self) -> None:
        """No resampling when source and target have the same rate."""
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        s1 = await backend.connect("room-1", "user-1", "voice")
        s1.metadata["input_sample_rate"] = 16000
        s2 = await backend.connect("room-1", "user-2", "voice")
        s2.metadata["input_sample_rate"] = 16000

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)

        frame = _make_frame([1000] * 160, sample_rate=16000)
        bridge.forward(s1, frame)

        assert len(backend.sent_audio) == 1
        # Same rate — data passes through unchanged
        assert backend.sent_audio[0][1] == frame.data

    async def test_the_processor_receives_the_frame_at_the_target_s_rate(self) -> None:
        """RFC §12.7.4: the bridge converts each frame to the target session's
        output rate before the target's frame processor (its outbound
        pipeline) sees it (RMK-2052)."""
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        s1 = await backend.connect("room-1", "user-1", "voice")
        s1.metadata["input_sample_rate"] = 16000
        s2 = await backend.connect("room-1", "user-2", "voice")
        s2.metadata["input_sample_rate"] = 8000

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)

        seen: list[tuple[int, int]] = []

        def processor(target_session, frame):
            seen.append((frame.sample_rate, len(frame.data)))
            return AudioChunk(data=frame.data, sample_rate=frame.sample_rate, channels=1)

        bridge.set_frame_processor(processor)

        bridge.forward(s1, _make_frame([1000] * 160, sample_rate=16000))

        assert seen == [(8000, 160)]

    @pytest.mark.parametrize(
        ("declared", "received"),
        [(None, 160 * 2), (16000, 320 * 2)],
        ids=["no transport format", "a 16 kHz transport format"],
    )
    async def test_a_bridged_channel_s_pipeline_converts_to_its_transport_format(
        self, declared: int | None, received: int
    ) -> None:
        """RFC §12.7.4 (RMK-2052): a 20 ms frame from a 16 kHz session reaches
        an 8 kHz session at 8 kHz, unless the channel's pipeline declares a
        transport format, to which its resampler then converts it."""
        backend = MockVoiceBackend()
        pipeline = None
        if declared is not None:
            rate = AudioFormat(sample_rate=declared)
            contract = AudioPipelineContract(
                transport_inbound_format=rate, transport_outbound_format=rate
            )
            pipeline = AudioPipelineConfig(contract=contract)
        channel = VoiceChannel("voice", backend=backend, bridge=True, pipeline=pipeline)
        kit = RoomKit(voice=backend)
        kit.register_channel(channel)
        await kit.create_room(room_id="room-1")
        await kit.attach_channel("room-1", "voice")
        alice = await kit.connect_voice(
            "room-1", "alice", "voice", metadata={"input_sample_rate": 16000}
        )
        bob = await kit.connect_voice(
            "room-1", "bob", "voice", metadata={"input_sample_rate": 8000}
        )

        await backend.simulate_audio_received(alice, _make_frame([500] * 320))
        try:
            await until(lambda: any(sid == bob.id for sid, _ in backend.sent_audio))
        finally:
            await kit.close()

        assert [len(data) for sid, data in backend.sent_audio if sid == bob.id] == [received]

    async def test_resample_8k_to_48k(self) -> None:
        """Bridge resamples 8kHz SIP audio to 48kHz WebRTC."""
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        s1 = await backend.connect("room-1", "sip-user", "voice")
        s1.metadata["input_sample_rate"] = 8000
        s2 = await backend.connect("room-1", "webrtc-user", "voice")
        s2.metadata["input_sample_rate"] = 48000

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)

        # 80 samples at 8kHz = 10ms
        frame_8k = _make_frame([1000] * 80, sample_rate=8000)
        bridge.forward(s1, frame_8k)

        assert len(backend.sent_audio) == 1
        sent_data = backend.sent_audio[0][1]
        # 48kHz, 10ms = 480 samples = 960 bytes
        assert len(sent_data) == 960

    async def test_mix_cross_rate_resamples_before_mixing(
        self, mixing_clock: VirtualClock
    ) -> None:
        """Mix strategy resamples all source frames to target rate before mixing."""
        backend = MockVoiceBackend()
        config = AudioBridgeConfig(mixing_strategy="mix")
        bridge = AudioBridge(config)

        # s1 at 8kHz, s2 at 16kHz, s3 at 16kHz (target)
        s1 = await backend.connect("room-1", "sip-user", "voice")
        s1.metadata["input_sample_rate"] = 8000
        s2 = await backend.connect("room-1", "webrtc-user", "voice")
        s2.metadata["input_sample_rate"] = 16000
        s3 = await backend.connect("room-1", "listener", "voice")
        s3.metadata["input_sample_rate"] = 16000

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)
        bridge.add_session(s3, "room-1", backend)

        # s1 sends 10ms at 8kHz (80 samples)
        bridge.forward(s1, _make_frame([1000] * 80, sample_rate=8000))
        # s2 sends 10ms at 16kHz (160 samples)
        bridge.forward(s2, _make_frame([2000] * 160, sample_rate=16000))
        await _past_a_mixing_window(mixing_clock)
        bridge.close()

        # s3 (16kHz) receives one mix where s1's 8kHz frame was resampled to
        # 16kHz before mixing: 160 samples * 2 bytes = 320 bytes (16kHz, 10ms)
        [last] = [data for sid, data in backend.sent_audio if sid == s3.id]
        assert len(last) == 320

    async def test_enabled_false_disables_forwarding(self) -> None:
        """Setting enabled=False stops all forwarding."""
        backend = MockVoiceBackend()
        config = AudioBridgeConfig(enabled=False)
        bridge = AudioBridge(config)

        s1 = await backend.connect("room-1", "user-1", "voice")
        s2 = await backend.connect("room-1", "user-2", "voice")

        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)

        bridge.forward(s1, _make_frame([1000] * 160))
        assert len(backend.sent_audio) == 0


# The rates a bridge meets: WebRTC (48 kHz), telephony (8 kHz), wideband
# (16 kHz) and 24 kHz transports, each way. The thresholds are the pipeline
# default's (RMK-2029), which the bridge's conversion meets too (RMK-2283).
_BRIDGE_PAIRS = [
    (48000, 8000),
    (8000, 48000),
    (48000, 16000),
    (16000, 48000),
    (16000, 8000),
    (8000, 16000),
    (24000, 16000),
    (16000, 24000),
]


async def _bridged_pair(
    bridge: AudioBridge, backend: MockVoiceBackend, src: int, dst: int
) -> tuple[object, object]:
    speaker = await backend.connect("room-1", "speaker", "voice")
    speaker.metadata["input_sample_rate"] = src
    listener = await backend.connect("room-1", "listener", "voice")
    listener.metadata["input_sample_rate"] = dst
    bridge.add_session(speaker, "room-1", backend)
    bridge.add_session(listener, "room-1", backend)
    return speaker, listener


def _tone_frames(rate: int, hz: float) -> list[AudioFrame]:
    pcm = np.rint(figures.AMPLITUDE * np.sin(2 * np.pi * hz * np.arange(rate) / rate))
    step = rate // figures.FRAMES_PER_SECOND
    data = pcm.astype(np.int16)
    return [
        AudioFrame(data=data[i : i + step].tobytes(), sample_rate=rate)
        for i in range(0, rate - step + 1, step)
    ]


async def _through_the_bridge(frames: list[AudioFrame], src: int, dst: int) -> np.ndarray:
    """What a listener at *dst* hears of *frames* sent at *src*, settled."""
    backend = MockVoiceBackend()
    bridge = AudioBridge()
    speaker, _ = await _bridged_pair(bridge, backend, src, dst)
    for frame in frames:
        bridge.forward(speaker, frame)
    return figures.settled(
        [np.frombuffer(data, dtype=np.int16).astype(np.float64) for _, data in backend.sent_audio]
    )


@pytest.mark.parametrize(("src", "dst"), _BRIDGE_PAIRS)
async def test_the_bridge_leaves_a_tone_clean(src: int, dst: int) -> None:
    heard = await _through_the_bridge(_tone_frames(src, figures.TONE_HZ), src, dst)
    assert figures.thdn_db(heard, dst, figures.TONE_HZ) <= figures.THDN_DB


@pytest.mark.parametrize(("src", "dst"), [p for p in _BRIDGE_PAIRS if p[1] < p[0]])
async def test_the_bridge_removes_what_the_listener_s_rate_cannot_carry(
    src: int, dst: int
) -> None:
    high = _tone_frames(src, figures.alias_tone_hz(src, dst))
    heard = await _through_the_bridge(high, src, dst)
    sent = np.concatenate([np.frombuffer(f.data, dtype=np.int16) for f in high])
    assert figures.level_db(heard, sent.astype(np.float64)) <= figures.ALIAS_DB


@pytest.mark.parametrize("moves", [False, True], ids=["removed", "in another room"])
async def test_a_session_back_in_the_bridge_does_not_open_with_what_it_said_before(
    moves: bool,
) -> None:
    """The bridge's conversion keeps a leg's last samples for its next frame:
    a session that leaves takes its legs with it (RMK-2283)."""
    backend = MockVoiceBackend()
    bridge = AudioBridge()
    speaker, listener = await _bridged_pair(bridge, backend, 48000, 8000)
    for frame in _tone_frames(48000, figures.TONE_HZ)[:5]:
        bridge.forward(speaker, frame)
    if moves:
        bridge.add_session(speaker, "room-2", backend)
    else:
        bridge.remove_session(speaker.id)
    bridge.add_session(speaker, "room-1", backend)
    backend.sent_audio.clear()

    bridge.forward(speaker, AudioFrame(data=bytes(1920), sample_rate=48000))

    [(_, opening)] = backend.sent_audio
    assert np.abs(np.frombuffer(opening, dtype=np.int16)).max() == 0


async def test_two_bridges_keep_their_legs_apart() -> None:
    """Two channels' bridges may carry sessions of the same ids: neither
    hears the other's audio (RMK-2283)."""
    loud_backend, quiet_backend = MockVoiceBackend(), MockVoiceBackend()
    loud, quiet = AudioBridge(), AudioBridge()
    speaker, _ = await _bridged_pair(loud, loud_backend, 48000, 8000)
    quiet.add_session(speaker, "room-1", quiet_backend)
    for session, _ in loud.get_bridged_sessions("room-1"):
        if session.id != speaker.id:
            quiet.add_session(session, "room-1", quiet_backend)
    for frame in _tone_frames(48000, figures.TONE_HZ)[:5]:
        loud.forward(speaker, frame)

    quiet.forward(speaker, AudioFrame(data=bytes(1920), sample_rate=48000))

    [(_, opening)] = quiet_backend.sent_audio
    assert np.abs(np.frombuffer(opening, dtype=np.int16)).max() == 0


async def test_a_closed_bridge_keeps_nothing_of_the_audio_it_carried() -> None:
    """close() releases every leg: sessions bridged again do not open with
    what the bridge kept before (RMK-2283)."""
    backend = MockVoiceBackend()
    bridge = AudioBridge()
    speaker, listener = await _bridged_pair(bridge, backend, 48000, 8000)
    for frame in _tone_frames(48000, figures.TONE_HZ)[:5]:
        bridge.forward(speaker, frame)
    bridge.close()
    bridge.add_session(speaker, "room-1", backend)
    bridge.add_session(listener, "room-1", backend)
    backend.sent_audio.clear()

    bridge.forward(speaker, AudioFrame(data=bytes(1920), sample_rate=48000))

    [(_, opening)] = backend.sent_audio
    assert np.abs(np.frombuffer(opening, dtype=np.int16)).max() == 0


@pytest.mark.parametrize("leaving", ["speaker", "listener"])
@pytest.mark.parametrize("strategy", ["forward", "mix"])
async def test_a_session_that_leaves_while_its_frame_is_converted_leaves_nothing(
    strategy: str, leaving: str, monkeypatch: pytest.MonkeyPatch, mixing_clock: VirtualClock
) -> None:
    """remove_session() may come from another thread while forward() converts
    a frame, outside the bridge's lock, whether the session leaving sent the
    frame or listens to it: the frame is not mixed for good, and back in the
    bridge the session does not hear that frame's end (RMK-2283)."""
    backend = MockVoiceBackend()
    bridge = AudioBridge(AudioBridgeConfig(mixing_strategy=strategy))
    rates = {"speaker": 48000, "talker": 16000, "listener": 16000}
    sessions = {}
    for name, rate in rates.items():
        session = await backend.connect("room-1", name, "voice")
        session.metadata["input_sample_rate"] = rate
        bridge.add_session(session, "room-1", backend)
        sessions[name] = session
    speaker, listener, leaver = sessions["speaker"], sessions["listener"], sessions[leaving]
    resampler = bridge._resampler
    convert = resampler.resample

    def leave_during_conversion(*args: object, **kwargs: object) -> AudioFrame:
        converted = convert(*args, **kwargs)
        bridge.remove_session(leaver.id)  # as if from another thread, here
        return converted

    # The speaker's frame is converted for the talker, then for the listener.
    monkeypatch.setattr(resampler, "resample", leave_during_conversion)
    bridge.forward(speaker, _make_frame([8000] * 960, sample_rate=48000))
    monkeypatch.undo()

    if leaving == "speaker":
        backend.sent_audio.clear()
        bridge.forward(sessions["talker"], _make_frame([1000] * 320))
        await _past_a_mixing_window(mixing_clock)
        heard = [data for sid, data in backend.sent_audio if sid == listener.id]
        assert [struct.unpack("<320h", data)[100] for data in heard] == [1000]

    # The talker goes, so that the listener hears the speaker alone in either strategy.
    bridge.remove_session(sessions["talker"].id)
    bridge.add_session(leaver, "room-1", backend)
    backend.sent_audio.clear()
    bridge.forward(speaker, _make_frame([0] * 960, sample_rate=48000))
    await _past_a_mixing_window(mixing_clock)
    bridge.close()

    # Silence: forwarded as is, or, mixed, not sent at all (RFC §12.7.5).
    assert {sid for sid, _ in backend.sent_audio} <= {listener.id}
    peaks = [max(map(abs, struct.unpack("<320h", data))) for _, data in backend.sent_audio]
    assert peaks == ([0] if strategy == "forward" else [])


@pytest.mark.parametrize("frame_ms", [10, 20, 30])
async def test_a_mix_carries_a_talker_s_tone_clean_across_frames_and_windows(
    frame_ms: int, mixing_clock: VirtualClock
) -> None:
    """Each window takes the next samples a leg holds, whatever its frames'
    length: the listener hears a talker's tone once and whole, no sample
    repeated, dropped or moved at a frame's or a window's edge (RMK-2051).
    A frame mixed again, or converted a second time through the talker's
    stream, would break the tone."""
    backend = MockVoiceBackend()
    bridge = AudioBridge(AudioBridgeConfig(mixing_strategy="mix"))
    rates = {"talker": 48000, "quiet": 16000, "listener": 8000}
    sessions = {}
    for name, rate in rates.items():
        session = await backend.connect("room-1", name, "voice")
        session.metadata["input_sample_rate"] = rate
        bridge.add_session(session, "room-1", backend)
        sessions[name] = session
    # 440 Hz: a frame does not end as the one before it did.
    tone = b"".join(f.data for f in _tone_frames(48000, 440.0))
    step = 48000 * frame_ms // 1000 * 2
    frames = [
        AudioFrame(data=tone[i : i + step], sample_rate=48000) for i in range(0, len(tone), step)
    ]
    silence = AudioFrame(data=bytes(640), sample_rate=16000)

    elapsed = 0
    for frame in frames:
        bridge.forward(sessions["talker"], frame)
        for _ in range(frame_ms // 10):
            if elapsed % 20 == 0:
                bridge.forward(sessions["quiet"], silence)
            await _past_a_mixing_window(mixing_clock, ms=10)
            elapsed += 10
    await _past_a_mixing_window(mixing_clock, ms=100)
    bridge.close()

    heard = [
        np.frombuffer(data, dtype=np.int16).astype(np.float64)
        for sid, data in backend.sent_audio
        if sid == sessions["listener"].id
    ]
    assert figures.thdn_db(figures.settled(heard), 8000, 440.0) <= figures.THDN_DB
    # One second sent, one heard: but for the conversion's kernel delay.
    assert 8000 - 16 <= sum(len(h) for h in heard) <= 8000


@pytest.mark.parametrize("participants", [3, 5])
async def test_a_mix_sends_each_listener_one_window_of_audio_per_window(
    participants: int, mixing_clock: VirtualClock
) -> None:
    """Each session sends one 20 ms frame in a window: each listener receives
    one mix of the others, 20 ms of audio, not one mix per frame sent, which
    played its audio N-1 times (RMK-2051)."""
    mixer = PythonMixerProvider()
    backend, bridge, sessions = await _mixing_room(participants, mixer)
    frames = {s.id: _make_frame([1000 * (i + 1)] * 320) for i, s in enumerate(sessions)}

    for session in sessions:
        bridge.forward(session, frames[session.id])
    await _past_a_mixing_window(mixing_clock)
    bridge.close()

    for listener in sessions:
        others = [frames[s.id] for s in sessions if s.id != listener.id]
        # (samples, first sample) of each chunk the listener received.
        assert _heard(backend, listener) == [(320, _decode_frame(mixer.mix(others))[0])]


class TestBridgeSessionQueries:
    """Tests for get_bridged_sessions and get_session_backend."""

    async def test_get_bridged_sessions_returns_all(self) -> None:
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        s1 = await backend.connect("room-1", "user-1", "voice")
        s2 = await backend.connect("room-1", "user-2", "voice")
        bridge.add_session(s1, "room-1", backend)
        bridge.add_session(s2, "room-1", backend)

        sessions = bridge.get_bridged_sessions("room-1")
        session_ids = {s.id for s, _ in sessions}
        assert session_ids == {s1.id, s2.id}

    async def test_get_bridged_sessions_empty_room(self) -> None:
        bridge = AudioBridge()
        assert bridge.get_bridged_sessions("nonexistent") == []

    async def test_get_session_backend_found(self) -> None:
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        s1 = await backend.connect("room-1", "user-1", "voice")
        bridge.add_session(s1, "room-1", backend)

        assert bridge.get_session_backend(s1.id) is backend

    async def test_get_session_backend_not_found(self) -> None:
        bridge = AudioBridge()
        assert bridge.get_session_backend("nonexistent") is None

    async def test_output_sample_rate_from_metadata(self) -> None:
        """Output sample rate is read from session metadata."""
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        s1 = await backend.connect("room-1", "user-1", "voice")
        s1.metadata["input_sample_rate"] = 48000
        s1.metadata["output_sample_rate"] = 24000

        bridge.add_session(s1, "room-1", backend)

        # Check internal state
        bs = bridge._rooms["room-1"][s1.id]
        assert bs.sample_rate == 48000
        assert bs.output_sample_rate == 24000

    async def test_output_sample_rate_defaults_to_input(self) -> None:
        """output_sample_rate defaults to input_sample_rate when not set."""
        backend = MockVoiceBackend()
        bridge = AudioBridge()

        s1 = await backend.connect("room-1", "user-1", "voice")
        s1.metadata["input_sample_rate"] = 8000

        bridge.add_session(s1, "room-1", backend)

        bs = bridge._rooms["room-1"][s1.id]
        assert bs.output_sample_rate == 8000


# ======================================================================
# Phase 1.2: BEFORE_BRIDGE_AUDIO hook wiring
# ======================================================================


class TestBeforeBridgeAudioHook:
    """Tests for BEFORE_BRIDGE_AUDIO hook via RoomKit integration."""

    async def _setup_bridged_kit(self, *, with_vad: bool = False):
        """Create a RoomKit with a bridged VoiceChannel and two sessions."""
        from roomkit import RoomKit, VoiceChannel
        from roomkit.models.channel import ChannelBinding
        from roomkit.models.enums import ChannelType
        from roomkit.voice.pipeline.config import AudioPipelineConfig

        backend = MockVoiceBackend()
        pipeline_cfg = AudioPipelineConfig()
        if with_vad:
            from roomkit.voice.pipeline.vad.base import VADEvent, VADEventType
            from roomkit.voice.pipeline.vad.mock import MockVADProvider

            pipeline_cfg = AudioPipelineConfig(
                vad=MockVADProvider(
                    events=[
                        VADEvent(type=VADEventType.SPEECH_START),
                        VADEvent(
                            type=VADEventType.SPEECH_END,
                            audio_bytes=b"speech",
                            duration_ms=500.0,
                        ),
                    ]
                )
            )

        voice = VoiceChannel(
            "voice",
            backend=backend,
            bridge=True,
            pipeline=pipeline_cfg,
        )
        kit = RoomKit()
        kit.register_channel(voice)
        room = await kit.create_room(room_id="room-1")
        await kit.attach_channel(room.id, "voice")

        s1 = await backend.connect("room-1", "user-1", "voice")
        s2 = await backend.connect("room-1", "user-2", "voice")
        binding = ChannelBinding(
            room_id="room-1", channel_id="voice", channel_type=ChannelType.VOICE
        )
        voice.bind_session(s1, "room-1", binding)
        voice.bind_session(s2, "room-1", binding)

        return kit, voice, backend, s1, s2

    async def test_hook_fires_before_forwarding(self) -> None:
        """BEFORE_BRIDGE_AUDIO hook fires for bridged frames."""
        from roomkit import HookExecution, HookResult, HookTrigger

        kit, voice, backend, s1, s2 = await self._setup_bridged_kit()
        captured = []

        @kit.hook(HookTrigger.BEFORE_BRIDGE_AUDIO, execution=HookExecution.SYNC)
        async def on_bridge(event, ctx):
            captured.append(event)
            return HookResult.allow()

        frame = AudioFrame(data=b"\x01\x02" * 160, sample_rate=16000)
        await backend.simulate_audio_received(s1, frame)
        await _until(lambda: any(sid == s2.id for sid, _ in backend.sent_audio))

        assert len(captured) >= 1
        assert captured[0].session.id == s1.id
        assert captured[0].frame is frame

        # Audio should still be forwarded
        forwarded = [sid for sid, _ in backend.sent_audio if sid == s2.id]
        assert len(forwarded) >= 1
        await kit.close()

    async def test_hook_blocks_frame(self) -> None:
        """BEFORE_BRIDGE_AUDIO hook can block a frame from being forwarded."""
        from roomkit import HookExecution, HookResult, HookTrigger

        kit, voice, backend, s1, s2 = await self._setup_bridged_kit()

        blocked = []

        @kit.hook(HookTrigger.BEFORE_BRIDGE_AUDIO, execution=HookExecution.SYNC)
        async def block_all(event, ctx):
            blocked.append(event)
            return HookResult.block(reason="muted")

        frame = AudioFrame(data=b"\x01\x02" * 160, sample_rate=16000)
        await backend.simulate_audio_received(s1, frame)
        await _decided(blocked)

        # No audio should have been forwarded
        forwarded = [sid for sid, _ in backend.sent_audio if sid == s2.id]
        assert len(forwarded) == 0
        await kit.close()

    async def test_hook_selective_block(self) -> None:
        """BEFORE_BRIDGE_AUDIO hook can selectively block by session."""
        from roomkit import HookExecution, HookResult, HookTrigger

        kit, voice, backend, s1, s2 = await self._setup_bridged_kit()

        decided = []

        @kit.hook(HookTrigger.BEFORE_BRIDGE_AUDIO, execution=HookExecution.SYNC)
        async def block_s1_only(event, ctx):
            decided.append(event.session.id)
            if event.session.id == s1.id:
                return HookResult.block(reason="s1_muted")
            return HookResult.allow()

        # Audio from s1 should be blocked
        frame = AudioFrame(data=b"\x01\x02" * 160, sample_rate=16000)
        await backend.simulate_audio_received(s1, frame)
        await _decided(decided)
        assert decided == [s1.id]

        forwarded_from_s1 = [sid for sid, _ in backend.sent_audio if sid == s2.id]
        assert len(forwarded_from_s1) == 0, "Audio from s1 should be blocked"

        # Audio from s2 should pass through
        await backend.simulate_audio_received(s2, frame)
        await _until(lambda: any(sid == s1.id for sid, _ in backend.sent_audio))

        forwarded_from_s2 = [sid for sid, _ in backend.sent_audio if sid == s1.id]
        assert len(forwarded_from_s2) >= 1, "Audio from s2 should pass through"
        await kit.close()

    async def test_no_hook_fast_path(self) -> None:
        """Without hooks, bridge forwards directly (no event-loop scheduling)."""
        kit, voice, backend, s1, s2 = await self._setup_bridged_kit()

        # No BEFORE_BRIDGE_AUDIO hook registered — fast path
        frame = AudioFrame(data=b"\x01\x02" * 160, sample_rate=16000)
        await backend.simulate_audio_received(s1, frame)

        # Audio forwarded immediately (sync path)
        forwarded = [(sid, data) for sid, data in backend.sent_audio if sid == s2.id]
        assert len(forwarded) >= 1
        assert forwarded[0][1] == frame.data
        await kit.close()


# ======================================================================
# Phase 3.1: Bridge + STT (transcription alongside bridge)
# ======================================================================


class TestBridgeCapacity:
    """A join the bridge has no room for binds nothing (RFC §12.7.2)."""

    @staticmethod
    async def _full_room() -> tuple[RoomKit, MockVoiceBackend, list[str]]:
        backend = MockVoiceBackend()
        speech = [
            VADEvent(type=VADEventType.SPEECH_START),
            VADEvent(type=VADEventType.SPEECH_END, audio_bytes=b"\x00\x01" * 160),
        ]
        voice = VoiceChannel(
            "voice",
            backend=backend,
            stt=MockSTTProvider(transcripts=["carol speaks"]),
            pipeline=AudioPipelineConfig(vad=MockVADProvider(events=speech)),
            bridge=AudioBridgeConfig(max_participants=2),
        )
        kit = RoomKit()
        kit.register_channel(voice)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "voice")
        heard: list[str] = []

        @kit.hook(HookTrigger.ON_TRANSCRIPTION, execution=HookExecution.ASYNC)
        async def on_transcription(event: object, ctx: object) -> None:
            heard.append(event.text)  # type: ignore[attr-defined]

        await kit.join("r1", "voice", participant_id="alice")
        await kit.join("r1", "voice", participant_id="bob")
        return kit, backend, heard

    async def test_a_session_joined_past_max_participants_is_not_bound(self) -> None:
        kit, backend, heard = await self._full_room()
        carol = await backend.connect("r1", "carol", "voice")

        with pytest.raises(RuntimeError, match="max bridge participants"):
            await kit.join("r1", "voice", session=carol)
        frame = AudioFrame(data=b"\x00\x01" * 160, sample_rate=16000)
        await backend.simulate_audio_received(carol, frame)
        await backend.simulate_audio_received(carol, frame)
        await kit.close()

        assert heard == []
        timeline = await kit.get_timeline("r1")
        assert [e for e in timeline if e.source.participant_id == "carol"] == []
        assert [sid for sid, _ in backend.sent_audio] == []

    async def test_a_session_the_kit_made_for_a_refused_join_is_hung_up(self) -> None:
        kit, backend, _ = await self._full_room()

        with pytest.raises(RuntimeError, match="max bridge participants"):
            await kit.join("r1", "voice", participant_id="carol")

        carol = next(s for s in backend.list_sessions("r1") if s.participant_id == "carol")
        assert carol.state.value == "ended"
        await kit.close()

    async def test_a_hang_up_that_fails_leaves_the_refusal_to_the_caller(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        kit, backend, _ = await self._full_room()

        async def broken_disconnect(session: object) -> None:
            raise ConnectionError("transport gone")

        monkeypatch.setattr(backend, "disconnect", broken_disconnect)
        with pytest.raises(RuntimeError, match="max bridge participants"):
            await kit.join("r1", "voice", participant_id="carol")
        await kit.close()


class _TwoRecordedRooms:
    """Alice and carol in the lobby, bob in the meeting, on one voice channel."""

    def __init__(self, clock: VirtualClock, **bridge: object) -> None:
        self._clock = clock
        self.backend = MockVoiceBackend()
        self.kit = RoomKit()
        self.kit.register_channel(
            VoiceChannel(
                "voice",
                backend=self.backend,
                pipeline=AudioPipelineConfig(),
                bridge=AudioBridgeConfig(**bridge),  # type: ignore[arg-type]
            )
        )
        self.recorders = {"lobby": MockMediaRecorder(), "meeting": MockMediaRecorder()}
        self.calls: dict[str, VoiceSession] = {}

    async def open(self) -> None:
        for room_id, recorder in self.recorders.items():
            recording = RoomRecorderBinding(recorder=recorder, config=MediaRecordingConfig())
            await self.kit.create_room(room_id=room_id, recorders=[recording])
            await self.kit.attach_channel(room_id, "voice")
        for name, room_id in (("alice", "lobby"), ("carol", "lobby"), ("bob", "meeting")):
            await self.join(name, room_id)

    async def join(self, name: str, room_id: str) -> None:
        """Have *name* join *room_id*, from the room they are in, if any."""
        self.calls[name] = await self.kit.join(
            room_id, "voice", participant_id=name, session=self.calls.get(name)
        )

    async def reached_by(self, speaker: str) -> tuple[set[str], set[str]]:
        """Who hears what *speaker* says now, and the rooms that record it."""
        self.backend.sent_audio.clear()
        for recorder in self.recorders.values():
            recorder.chunks.clear()
        await self.backend.simulate_audio_received(self.calls[speaker], _make_frame([1000] * 320))
        for _ in range(2):  # the other room's wait may pend, this one's not yet
            await _past_a_mixing_window(self._clock)
        return (
            {name for name, call in self.calls.items() if _heard(self.backend, call)},
            {room_id for room_id, recorder in self.recorders.items() if recorder.chunks},
        )


@pytest.mark.parametrize("strategy", ["forward", "mix"])
class TestACallThatChangesRoom:
    """A live call joined to another room is heard and recorded there alone."""

    async def test_it_leaves_the_bridge_and_the_recording_of_the_first(
        self, strategy: str, mixing_clock: VirtualClock
    ) -> None:
        rooms = _TwoRecordedRooms(mixing_clock, mixing_strategy=strategy)
        async with rooms.kit:
            await rooms.open()
            assert await rooms.reached_by("alice") == ({"carol"}, {"lobby"})

            await rooms.join("alice", "meeting")

            assert await rooms.reached_by("alice") == ({"bob"}, {"meeting"})
            assert await rooms.reached_by("bob") == ({"alice"}, {"meeting"})
            assert await rooms.reached_by("carol") == (set(), {"lobby"})

            await rooms.join("alice", "lobby")

            assert await rooms.reached_by("alice") == ({"carol"}, {"lobby"})
            assert await rooms.reached_by("bob") == (set(), {"meeting"})

    async def test_refused_it_stays_in_the_first(
        self, strategy: str, mixing_clock: VirtualClock
    ) -> None:
        rooms = _TwoRecordedRooms(mixing_clock, mixing_strategy=strategy, max_participants=2)
        async with rooms.kit:
            await rooms.open()
            await rooms.join("dave", "meeting")

            with pytest.raises(RuntimeError, match="max bridge participants"):
                await rooms.join("alice", "meeting")

            assert await rooms.reached_by("alice") == ({"carol"}, {"lobby"})
            assert await rooms.reached_by("carol") == ({"alice"}, {"lobby"})
            assert await rooms.reached_by("bob") == ({"dave"}, {"meeting"})


class TestBridgeWithSTT:
    """Verify bridge forwarding and STT transcription fire from the same frames."""

    async def test_bridge_and_stt_both_fire(self) -> None:
        """Audio frames trigger both bridge forwarding and STT transcription."""
        from roomkit import (
            HookExecution,
            HookResult,
            HookTrigger,
            RoomKit,
            VoiceChannel,
        )
        from roomkit.models.channel import ChannelBinding
        from roomkit.models.enums import ChannelType
        from roomkit.voice.pipeline.config import AudioPipelineConfig
        from roomkit.voice.pipeline.vad.base import VADEvent, VADEventType
        from roomkit.voice.pipeline.vad.mock import MockVADProvider
        from roomkit.voice.stt.mock import MockSTTProvider

        backend = MockVoiceBackend()
        stt = MockSTTProvider(transcripts=["Hello from Alice"])
        vad = MockVADProvider(
            events=[
                VADEvent(type=VADEventType.SPEECH_START),
                None,
                None,
                VADEvent(
                    type=VADEventType.SPEECH_END,
                    audio_bytes=b"speech-alice",
                    duration_ms=1000.0,
                ),
            ]
        )

        voice = VoiceChannel(
            "voice",
            backend=backend,
            stt=stt,
            bridge=True,
            pipeline=AudioPipelineConfig(vad=vad),
        )
        kit = RoomKit()
        kit.register_channel(voice)
        room = await kit.create_room(room_id="room-1")
        await kit.attach_channel(room.id, "voice")

        s1 = await backend.connect("room-1", "alice", "voice")
        s2 = await backend.connect("room-1", "bob", "voice")
        binding = ChannelBinding(
            room_id="room-1", channel_id="voice", channel_type=ChannelType.VOICE
        )
        voice.bind_session(s1, "room-1", binding)
        voice.bind_session(s2, "room-1", binding)

        transcripts = []

        @kit.hook(HookTrigger.ON_TRANSCRIPTION, execution=HookExecution.SYNC)
        async def on_transcription(event, ctx):
            transcripts.append(event.text)
            return HookResult.allow()

        # Send 4 frames from Alice to trigger VAD cycle
        frame = AudioFrame(data=b"\x00\x80" * 160, sample_rate=16000)
        for _ in range(4):
            await backend.simulate_audio_received(s1, frame)

        await _until(lambda: bool(transcripts))

        # Bridge: Bob should have received forwarded audio
        forwarded_to_bob = [sid for sid, _ in backend.sent_audio if sid == s2.id]
        assert len(forwarded_to_bob) >= 1, "Bridge did not forward audio to Bob"

        # STT: Transcription hook should have fired
        assert len(transcripts) >= 1, "STT transcription did not fire"
        assert transcripts[0] == "Hello from Alice"

        await kit.close()


# ======================================================================
# Phase 3.2: Bridge + TTS (AI speaking into bridged call)
# ======================================================================


class TestBridgeWithTTS:
    """Verify TTS audio and bridge audio work concurrently."""

    async def test_tts_and_bridge_coexist(self) -> None:
        """TTS say() works while bridge is active — both produce audio."""
        from roomkit import RoomKit, VoiceChannel
        from roomkit.models.channel import ChannelBinding
        from roomkit.models.enums import ChannelType
        from roomkit.voice.pipeline.config import AudioPipelineConfig
        from roomkit.voice.tts.mock import MockTTSProvider

        backend = MockVoiceBackend()
        tts = MockTTSProvider()

        voice = VoiceChannel(
            "voice",
            backend=backend,
            tts=tts,
            bridge=True,
            pipeline=AudioPipelineConfig(),
        )
        kit = RoomKit()
        kit.register_channel(voice)
        room = await kit.create_room(room_id="room-1")
        await kit.attach_channel(room.id, "voice")

        s1 = await backend.connect("room-1", "alice", "voice")
        s2 = await backend.connect("room-1", "bob", "voice")
        binding = ChannelBinding(
            room_id="room-1", channel_id="voice", channel_type=ChannelType.VOICE
        )
        voice.bind_session(s1, "room-1", binding)
        voice.bind_session(s2, "room-1", binding)

        # Bridge: Alice sends audio, Bob should receive it
        frame = AudioFrame(data=b"\x01\x02" * 160, sample_rate=16000)
        await backend.simulate_audio_received(s1, frame)

        forwarded_to_bob = [sid for sid, _ in backend.sent_audio if sid == s2.id]
        assert len(forwarded_to_bob) >= 1, "Bridge should forward Alice's audio to Bob"

        # TTS: AI speaks into the call for session s1
        backend.sent_audio.clear()
        await voice.say(s1, "Hello Alice, I am the AI moderator.")
        await _until(lambda: any(sid == s1.id for sid, _ in backend.sent_audio))

        # TTS should have produced audio sent to s1
        tts_to_alice = [sid for sid, _ in backend.sent_audio if sid == s1.id]
        assert len(tts_to_alice) >= 1, "TTS should send audio to Alice"

        await kit.close()


# ======================================================================
# Phase 3.3: Bridge + Interruption
# ======================================================================


class TestBridgeWithInterruption:
    """Verify barge-in cancels TTS but bridge audio continues."""

    async def test_interruption_does_not_stop_bridge(self) -> None:
        """When TTS is cancelled by barge-in, bridge forwarding continues."""
        from roomkit import RoomKit, VoiceChannel
        from roomkit.models.channel import ChannelBinding
        from roomkit.models.enums import ChannelType
        from roomkit.voice.interruption import InterruptionConfig, InterruptionStrategy
        from roomkit.voice.pipeline.config import AudioPipelineConfig
        from roomkit.voice.pipeline.vad.base import VADEvent, VADEventType
        from roomkit.voice.pipeline.vad.mock import MockVADProvider
        from roomkit.voice.tts.mock import MockTTSProvider

        backend = MockVoiceBackend()
        tts = MockTTSProvider()
        # VAD events: speech start triggers barge-in during TTS playback
        vad = MockVADProvider(
            events=[
                VADEvent(type=VADEventType.SPEECH_START),
                None,
                None,
                VADEvent(
                    type=VADEventType.SPEECH_END,
                    audio_bytes=b"speech",
                    duration_ms=500.0,
                ),
            ]
        )

        voice = VoiceChannel(
            "voice",
            backend=backend,
            tts=tts,
            bridge=True,
            pipeline=AudioPipelineConfig(vad=vad),
            interruption=InterruptionConfig(strategy=InterruptionStrategy.IMMEDIATE),
        )
        kit = RoomKit()
        kit.register_channel(voice)
        room = await kit.create_room(room_id="room-1")
        await kit.attach_channel(room.id, "voice")

        s1 = await backend.connect("room-1", "alice", "voice")
        s2 = await backend.connect("room-1", "bob", "voice")
        binding = ChannelBinding(
            room_id="room-1", channel_id="voice", channel_type=ChannelType.VOICE
        )
        voice.bind_session(s1, "room-1", binding)
        voice.bind_session(s2, "room-1", binding)

        # Start TTS for Alice (simulates AI speaking)
        await voice.say(s1, "Hello Alice, this is a long message from the AI.")

        # Alice speaks (barge-in) — this should cancel TTS
        frame = AudioFrame(data=b"\x00\x80" * 160, sample_rate=16000)
        for _ in range(4):
            await backend.simulate_audio_received(s1, frame)
        await _until(lambda: any(sid == s2.id for sid, _ in backend.sent_audio))

        # Bridge should still forward Alice's audio to Bob
        forwarded_to_bob = [sid for sid, _ in backend.sent_audio if sid == s2.id]
        assert len(forwarded_to_bob) >= 1, (
            "Bridge should continue forwarding after TTS interruption"
        )

        # Bridge should still be functional — verify with a new frame
        backend.sent_audio.clear()
        frame2 = AudioFrame(data=b"\x02\x03" * 160, sample_rate=16000)
        await backend.simulate_audio_received(s1, frame2)

        forwarded_after = [sid for sid, _ in backend.sent_audio if sid == s2.id]
        assert len(forwarded_after) >= 1, "Bridge should still work after interruption"

        await kit.close()
