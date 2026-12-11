"""Tests for LocalAudioBackend."""

from __future__ import annotations

import asyncio
import logging
from itertools import pairwise
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from roomkit.voice.audio_frame import AudioFrame
from roomkit.voice.base import AudioChunk, VoiceCapability, VoiceSessionState
from roomkit.voice.capture import MockCaptureSource
from tests.voice.backends.fake_audio_devices import FakeMic, FakeSpeaker


def _mock_sounddevice() -> MagicMock:
    """Create a mock sounddevice module."""
    sd = MagicMock()
    sd.RawInputStream = FakeMic
    sd.RawOutputStream = FakeSpeaker
    sd.CallbackStop = type("CallbackStop", (Exception,), {})
    sd.play = MagicMock()
    sd.wait = MagicMock()
    sd.stop = MagicMock()
    return sd


def _make_backend(**kwargs):
    """Create a LocalAudioBackend with mocked sounddevice."""
    sd = _mock_sounddevice()
    with patch.dict("sys.modules", {"sounddevice": sd}):
        from roomkit.voice.backends.local import LocalAudioBackend

        backend = LocalAudioBackend(**kwargs)
        backend._sd = sd
        return backend, sd


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------


class TestLocalAudioBackendProperties:
    def test_name(self) -> None:
        backend, _ = _make_backend()
        assert backend.name == "LocalAudio"

    def test_capabilities_include_interruption(self) -> None:
        backend, _ = _make_backend()
        assert VoiceCapability.INTERRUPTION in backend.capabilities

    def test_custom_sample_rates(self) -> None:
        backend, _ = _make_backend(input_sample_rate=48000, output_sample_rate=44100)
        assert backend._input_sample_rate == 48000
        assert backend._output_sample_rate == 44100

    def test_custom_block_duration(self) -> None:
        backend, _ = _make_backend(block_duration_ms=40)
        assert backend._block_duration_ms == 40

    def test_custom_devices(self) -> None:
        backend, _ = _make_backend(input_device=1, output_device="speakers")
        assert backend._input_device == 1
        assert backend._output_device == "speakers"

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("input_sample_rate", 0),
            ("output_sample_rate", 0),
            ("channels", 0),
            ("block_duration_ms", 0),
            ("rt_prebuffer_ms", -1),
            ("output_latency_ms", 0),
            ("output_latency_ms", -20.0),
            ("output_latency_ms", float("nan")),
            ("output_latency_ms", float("inf")),
        ],
    )
    def test_invalid_audio_geometry_fails_fast(self, name: str, value: float) -> None:
        with pytest.raises(ValueError):
            _make_backend(**{name: value})


# ---------------------------------------------------------------------------
# Session management
# ---------------------------------------------------------------------------


class TestLocalAudioSessionManagement:
    async def test_connect_creates_session(self) -> None:
        backend, _ = _make_backend()
        session = await backend.connect("room-1", "user-1", "voice-1")
        assert session.room_id == "room-1"
        assert session.participant_id == "user-1"
        assert session.channel_id == "voice-1"
        assert session.state == VoiceSessionState.ACTIVE

    async def test_connect_includes_metadata(self) -> None:
        backend, _ = _make_backend(input_sample_rate=48000)
        session = await backend.connect("room-1", "user-1", "voice-1")
        assert session.metadata["input_sample_rate"] == 48000
        assert session.metadata["backend"] == "local_audio"

    async def test_connect_merges_custom_metadata(self) -> None:
        backend, _ = _make_backend()
        session = await backend.connect("room-1", "user-1", "voice-1", metadata={"lang": "fr"})
        assert session.metadata["lang"] == "fr"
        assert "input_sample_rate" in session.metadata

    async def test_disconnect_ends_session(self) -> None:
        backend, _ = _make_backend()
        session = await backend.connect("room-1", "user-1", "voice-1")
        await backend.disconnect(session)
        assert session.state == VoiceSessionState.ENDED
        assert backend.get_session(session.id) is None

    async def test_get_session(self) -> None:
        backend, _ = _make_backend()
        session = await backend.connect("room-1", "user-1", "voice-1")
        found = backend.get_session(session.id)
        assert found is not None
        assert found.id == session.id

    async def test_get_session_not_found(self) -> None:
        backend, _ = _make_backend()
        assert backend.get_session("nonexistent") is None

    async def test_list_sessions_by_room(self) -> None:
        backend, _ = _make_backend()
        await backend.connect("room-1", "user-1", "voice-1")
        await backend.connect("room-1", "user-2", "voice-1")
        await backend.connect("room-2", "user-3", "voice-1")

        assert len(backend.list_sessions("room-1")) == 2
        assert len(backend.list_sessions("room-2")) == 1

    async def test_close_disconnects_all(self) -> None:
        backend, _ = _make_backend()
        s1 = await backend.connect("room-1", "user-1", "voice-1")
        s2 = await backend.connect("room-1", "user-2", "voice-1")
        await backend.close()
        assert s1.state == VoiceSessionState.ENDED
        assert s2.state == VoiceSessionState.ENDED


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------


class TestLocalAudioCallbacks:
    async def test_on_audio_received_registers(self) -> None:
        backend, _ = _make_backend()
        cb = MagicMock()
        backend.on_audio_received(cb)
        assert backend._audio_received_callback is cb

    async def test_on_barge_in_registers(self) -> None:
        backend, _ = _make_backend()
        cb = MagicMock()
        backend.on_barge_in(cb)
        assert cb in backend._barge_in_callbacks


# ---------------------------------------------------------------------------
# Microphone capture
# ---------------------------------------------------------------------------


class TestLocalAudioMicCapture:
    async def test_start_listening_creates_stream(self) -> None:
        backend, sd = _make_backend()

        mock_stream = MagicMock()
        sd.RawInputStream = MagicMock(return_value=mock_stream)

        session = await backend.connect("room-1", "user-1", "voice-1")
        await backend.start_listening(session)

        sd.RawInputStream.assert_called_once()
        mock_stream.start.assert_called_once()
        assert session.id in backend._input_streams

    async def test_start_listening_uses_correct_params(self) -> None:
        backend, sd = _make_backend(
            input_sample_rate=48000,
            channels=2,
            block_duration_ms=40,
            input_device=3,
        )

        mock_stream = MagicMock()
        sd.RawInputStream = MagicMock(return_value=mock_stream)

        session = await backend.connect("room-1", "user-1", "voice-1")
        await backend.start_listening(session)

        call_kwargs = sd.RawInputStream.call_args[1]
        assert call_kwargs["samplerate"] == 48000
        assert call_kwargs["channels"] == 2
        assert call_kwargs["blocksize"] == 48000 * 40 // 1000  # 1920
        assert call_kwargs["dtype"] == "int16"
        assert call_kwargs["device"] == 3

    async def test_stop_listening_closes_stream(self) -> None:
        backend, sd = _make_backend()

        mock_stream = MagicMock()
        sd.RawInputStream = MagicMock(return_value=mock_stream)

        session = await backend.connect("room-1", "user-1", "voice-1")
        await backend.start_listening(session)
        await backend.stop_listening(session)

        mock_stream.abort.assert_called_once()
        mock_stream.close.assert_called_once()
        assert session.id not in backend._input_streams

    async def test_stop_listening_noop_if_not_listening(self) -> None:
        backend, _ = _make_backend()
        session = await backend.connect("room-1", "user-1", "voice-1")
        # Should not raise
        await backend.stop_listening(session)

    async def test_start_listening_twice_is_noop(self) -> None:
        backend, sd = _make_backend()

        mock_stream = MagicMock()
        sd.RawInputStream = MagicMock(return_value=mock_stream)

        session = await backend.connect("room-1", "user-1", "voice-1")
        await backend.start_listening(session)
        await backend.start_listening(session)  # Second call is no-op

        # Only one stream created
        assert sd.RawInputStream.call_count == 1

    async def test_stop_listening_closes_even_if_stop_raises(self) -> None:
        """stream.close() must be called even if stream.stop() raises."""
        backend, sd = _make_backend()

        mock_stream = MagicMock()
        mock_stream.stop.side_effect = RuntimeError("PortAudio error")
        sd.RawInputStream = MagicMock(return_value=mock_stream)

        session = await backend.connect("room-1", "user-1", "voice-1")
        await backend.start_listening(session)
        await backend.stop_listening(session)

        mock_stream.abort.assert_called_once()
        mock_stream.close.assert_called_once()
        assert session.id not in backend._input_streams

    async def test_disconnect_stops_listening(self) -> None:
        backend, sd = _make_backend()

        mock_stream = MagicMock()
        sd.RawInputStream = MagicMock(return_value=mock_stream)

        session = await backend.connect("room-1", "user-1", "voice-1")
        await backend.start_listening(session)
        await backend.disconnect(session)

        mock_stream.abort.assert_called_once()
        mock_stream.close.assert_called_once()

    async def test_captured_audio_reaches_on_audio_received(self) -> None:
        backend, sd = _make_backend()
        sd.RawInputStream = FakeMic
        received: list[AudioFrame] = []
        backend.on_audio_received(lambda session, frame: received.append(frame))
        session = await backend.connect("room-1", "user-1", "voice-1")
        await backend.start_listening(session)

        pcm = b"\x00\x01" * 320
        backend._input_streams[session.id]._stream.held += pcm
        async with asyncio.timeout(2):
            while not received:
                await asyncio.sleep(0.005)
        await backend.stop_listening(session)

        assert [(f.data, f.sample_rate) for f in received] == [(pcm, 16000)]


# ---------------------------------------------------------------------------
# Speaker playback
# ---------------------------------------------------------------------------

_BLOCK = 960  # 20ms @ 24kHz mono int16
_PCM = b"\x01\x00"


def _drain_block(backend) -> bytes:
    """Play one 20 ms block at once, as if nothing waited in PortAudio's buffer."""
    speaker = backend._speaker
    played = speaker._take(_BLOCK // 2)
    speaker._report(speaker._ends)
    return played


def _speaker_backend(*, latency: float = 0.0, **kwargs):
    """A VoiceChannel-mode backend (24 kHz, 20 ms blocks) whose speaker streams
    are fakes; each records the arguments it was opened with."""
    backend, sd = _make_backend(output_sample_rate=24000, block_duration_ms=20, **kwargs)
    streams: list[FakeSpeaker] = []

    def raw_output_stream(**stream_kwargs):
        # What PortAudio reports counts the buffer.
        reported = latency + backend._speaker._kept_s
        streams.append(FakeSpeaker(**{**stream_kwargs, "latency": reported}))
        streams[-1].kwargs = stream_kwargs
        return streams[-1]

    sd.RawOutputStream = raw_output_stream
    return backend, streams


async def _play(backend, session, audio, *, blocks: int = 50) -> None:
    """send_audio() while the speaker plays its blocks, until it returns."""
    task = asyncio.create_task(backend.send_audio(session, audio))
    for _ in range(blocks):
        for _ in range(3):
            await asyncio.sleep(0)
        if task.done():
            break
        _drain_block(backend)
    await asyncio.wait_for(task, 1)


async def _response(nbytes: int = 1200):
    yield AudioChunk(data=_PCM * (nbytes // 2), sample_rate=24000)


async def _endless():
    while True:
        yield AudioChunk(data=_PCM * (_BLOCK // 2), sample_rate=24000)
        await asyncio.sleep(0)


class TestLocalAudioSpeakerPlayback:
    """VoiceChannel mode: every response plays on one persistent stream (RMK-551)."""

    async def test_responses_share_one_output_stream(self) -> None:
        """A stream per response restarts the echo delay an AEC tracks."""
        backend, streams = _speaker_backend()
        session = await backend.connect("room-1", "user-1", "voice-1")

        await _play(backend, session, _response())
        await _play(backend, session, _response())

        assert len(streams) == 1
        streams[0].start.assert_called_once()
        streams[0].stop.assert_not_called()
        streams[0].abort.assert_not_called()

    @pytest.mark.parametrize(
        ("platform", "kwargs", "latency", "kept"),
        [
            ("linux", {}, 0.085, 0.085),
            ("darwin", {}, 0.03, 0.085),
            ("linux", {"output_latency_ms": 200}, 0.2, 0.2),
            ("darwin", {"output_latency_ms": 200}, 0.1, 0.2),
            ("darwin", {"output_latency_ms": 20}, 0.03, 0.085),
        ],
    )
    async def test_the_output_stream_asks_portaudio_for_a_buffer_that_outlasts_a_hold(
        self, monkeypatch, platform: str, kwargs: dict, latency: float, kept: float
    ) -> None:
        """CoreAudio's buffer is at least twice the latency asked."""
        monkeypatch.setattr("sys.platform", platform)
        backend, streams = _speaker_backend(**kwargs)
        session = await backend.connect("room-1", "user-1", "voice-1")

        await _play(backend, session, _response())

        assert streams[0].kwargs["latency"] == pytest.approx(latency)
        assert backend._speaker._kept_s == pytest.approx(kept)

    async def test_send_audio_returns_once_the_response_has_played(self) -> None:
        backend, _ = _speaker_backend()
        session = await backend.connect("room-1", "user-1", "voice-1")
        played: list[int] = []
        backend.on_audio_played(lambda _s, frame: played.append(frame.metadata["played_bytes"]))

        task = asyncio.create_task(backend.send_audio(session, _response(1200)))
        await asyncio.sleep(0.01)
        assert not task.done()  # queued, not played
        _drain_block(backend)  # 960 bytes
        assert not task.done()
        _drain_block(backend)  # the last 240: drained
        await asyncio.wait_for(task, 1)

        assert played == [960, 240]
        assert backend.is_playing(session) is False

    async def test_raw_bytes_play_on_the_same_stream_with_their_reference(self) -> None:
        aec = MagicMock()
        aec.stream_delay_ms = 80
        backend, streams = _speaker_backend(input_sample_rate=24000, aec=aec)
        session = await backend.connect("room-1", "user-1", "voice-1")

        await _play(backend, session, _PCM * 600)

        backend._sd.play.assert_not_called()
        assert len(streams) == 1
        reference = b"".join(c.args[0].data for c in aec.feed_reference.call_args_list)
        assert reference.startswith(_PCM * 600)

    async def test_the_aec_runs_from_capture_to_the_end_of_the_session(self) -> None:
        """Never paused between responses: resumed, it came back a block out of
        step and missed the next response's echo (RMK-551)."""
        aec = MagicMock()
        backend, streams = _speaker_backend(input_sample_rate=24000, aec=aec)
        session = await backend.connect("room-1", "user-1", "voice-1")
        await backend.start_listening(session)
        assert len(streams) == 1  # the speaker opens with capture
        assert session.id in backend._aec_active_sessions

        for _ in range(2):
            await _play(backend, session, _response())
            for _ in range(100):  # 2 s between responses: silence, as reference
                _drain_block(backend)

        assert len(streams) == 1
        assert [c.args for c in aec.set_stream_active.call_args_list] == [(session.id, True)]
        assert aec.feed_reference.call_count >= 200
        await backend.disconnect(session)
        assert aec.set_stream_active.call_args_list[-1].args == (session.id, False)

    async def test_a_cut_leaves_the_aec_running(self) -> None:
        aec = MagicMock()
        backend, _ = _speaker_backend(input_sample_rate=24000, aec=aec, rt_prebuffer_ms=0)
        session = await backend.connect("room-1", "user-1", "voice-1")
        await backend.start_listening(session)
        task = asyncio.create_task(backend.send_audio(session, _endless()))
        await asyncio.sleep(0.01)
        _drain_block(backend)

        assert await backend.cancel_audio(session) is True
        await asyncio.wait_for(task, 1)
        assert backend._speaker.buffered_bytes == 0
        fed = aec.feed_reference.call_count
        for _ in range(50):
            assert _drain_block(backend) == b"\x00" * _BLOCK

        assert aec.feed_reference.call_count == fed + 50
        assert session.id in backend._aec_active_sessions
        assert all(c.args[1] is True for c in aec.set_stream_active.call_args_list)

    async def test_muted_capture_still_runs_through_the_aec(self) -> None:
        """The canceller's capture timeline never pauses; the frame is dropped after."""
        aec = MagicMock()
        aec.process.side_effect = lambda frame, stream: frame
        backend, _ = _speaker_backend(input_sample_rate=24000, aec=aec)
        delivered: list[AudioFrame] = []
        backend.on_audio_received(lambda _s, frame: delivered.append(frame))
        session = await backend.connect("room-1", "user-1", "voice-1")
        await backend.start_listening(session)
        backend.set_input_muted(session, True)
        handle = backend._make_frame_handler(session)

        handle(AudioFrame(data=_PCM * 480, sample_rate=24000))
        await asyncio.sleep(0)

        aec.process.assert_called_once()
        assert delivered == []

    async def test_stop_listening_stops_the_aec(self) -> None:
        aec = MagicMock()
        backend, _ = _speaker_backend(input_sample_rate=24000, aec=aec)
        session = await backend.connect("room-1", "user-1", "voice-1")
        await backend.start_listening(session)

        await backend.stop_listening(session)

        assert session.id not in backend._aec_active_sessions
        assert aec.set_stream_active.call_args_list[-1].args == (session.id, False)

    async def test_streamed_audio_waits_for_room_rather_than_dropping(self) -> None:
        backend, _ = _speaker_backend(rt_prebuffer_ms=0)
        backend._speaker._max_bytes = _BLOCK
        session = await backend.connect("room-1", "user-1", "voice-1")
        played: list[int] = []
        backend.on_audio_played(lambda _s, frame: played.append(frame.metadata["played_bytes"]))

        task = asyncio.create_task(backend.send_audio(session, _response(3 * _BLOCK)))
        async with asyncio.timeout(1):
            while not task.done():
                # The full queue is retried every block (20 ms): play what it holds,
                # and once the whole response is queued, play its end.
                queued = backend._speaker._buffered
                if queued or sum(played) + queued >= 3 * _BLOCK:
                    _drain_block(backend)
                await asyncio.sleep(0.002)
        await task

        assert sum(played) == 3 * _BLOCK

    async def test_played_frames_of_a_streamed_response(self) -> None:
        """Only while it plays; the channel, not the backend, ends its AEC."""
        backend, _ = _speaker_backend()  # no AEC: half-duplex
        session = await backend.connect("room-1", "user-1", "voice-1")
        frames: list[AudioFrame] = []
        backend.on_audio_played(lambda _s, frame: frames.append(frame))

        await _play(backend, session, _response())
        count = len(frames)
        _drain_block(backend)  # idle

        assert len(frames) == count
        assert sum(f.metadata["played_bytes"] for f in frames) == 1200
        assert all(f.metadata["playback_ended"] is False for f in frames)
        assert all(f.metadata["capture_paused"] for f in frames)
        # Nothing is reported once it has played: the reference stops there.
        assert all(f.metadata["reference_continues"] is False for f in frames)

    @pytest.mark.parametrize("disconnecting", ["its own", "another"])
    async def test_disconnect_releases_a_streamed_response(self, disconnecting: str) -> None:
        """Another session's disconnect closes the speaker under the response, and
        PortAudio's ALSA host never says a blocking stream stopped (RMK-973)."""
        backend, _ = _speaker_backend()
        session = await backend.connect("room-1", "user-1", "voice-1")
        other = await backend.connect("room-1", "user-2", "voice-1")
        task = asyncio.create_task(backend.send_audio(session, _response(1200)))
        async with asyncio.timeout(1):
            while backend._speaker.buffered_bytes < 1200:  # then it waits for the drain
                await asyncio.sleep(0)

        await backend.disconnect(session if disconnecting == "its own" else other)

        await asyncio.wait_for(task, 1)
        await backend.close()

    async def test_a_device_that_stops_releases_the_playback(self, caplog) -> None:
        backend, streams = _speaker_backend()
        session = await backend.connect("room-1", "user-1", "voice-1")
        task = asyncio.create_task(backend.send_audio(session, _response()))
        await asyncio.sleep(0.01)

        streams[0].gone = True  # the speaker's thread finds it so

        await asyncio.wait_for(task, 1)
        assert "stopped by the audio device" in caplog.text
        await _play(backend, session, _response())
        assert len(streams) == 2  # the next response opens a new one

    async def test_a_replaced_streams_late_stop_is_ignored(self) -> None:
        backend, streams = _speaker_backend()
        backend._speaker.open()
        late_stop = streams[0].kwargs["finished_callback"]
        backend._speaker.close()
        backend._speaker.open()

        late_stop()  # PortAudio's thread, after the stream was replaced

        assert backend._speaker.is_open

    async def test_the_aec_delay_is_seeded_from_both_streams_at_capture_start(self) -> None:
        aec = MagicMock()
        aec.stream_delay_ms = 0
        backend, _ = _speaker_backend(latency=0.0181, aec=aec)
        backend._sd.RawInputStream = FakeMic
        session = await backend.connect("room-1", "user-1", "voice-1")

        await backend.start_listening(session)  # the speaker opens with capture

        aec.set_stream_delay_ms.assert_called_once_with(38)  # and a block of capture

    async def test_an_echo_delay_past_webrtc_s_limit_is_capped_and_warned(self, caplog) -> None:
        """Past 500 ms, AEC3 is told 500 and lets the rest of the echo through,
        which the log says (RMK-554)."""
        aec = MagicMock()
        aec.stream_delay_ms = 0
        backend, _ = _speaker_backend(latency=0.55, aec=aec)
        session = await backend.connect("room-1", "user-1", "voice-1")

        with caplog.at_level(logging.WARNING, logger="roomkit.voice.local"):
            await backend.start_listening(session)
        await backend.stop_listening(session)

        aec.set_stream_delay_ms.assert_called_once_with(500)
        assert caplog.text.count("past WebRTC's 500 ms limit") == 1

    def test_with_an_aec_the_mic_stays_open_by_default(self) -> None:
        def mutes(**kwargs) -> bool:
            return _make_backend(**kwargs)[0]._mute_mic_during_playback

        assert mutes() is True
        assert mutes(aec=MagicMock()) is False
        assert mutes(aec=MagicMock(), mute_mic_during_playback=True) is True
        assert mutes(mute_mic_during_playback=False) is False

    async def test_is_playing_tracks_state(self) -> None:
        backend, _ = _make_backend()
        session = await backend.connect("room-1", "user-1", "voice-1")
        assert backend.is_playing(session) is False

        backend._playing_sessions.add(session.id)
        assert backend.is_playing(session) is True

    async def test_cancel_audio(self) -> None:
        backend, sd = _make_backend()
        session = await backend.connect("room-1", "user-1", "voice-1")

        # Nothing playing
        result = await backend.cancel_audio(session)
        assert result is False

        backend._playing_sessions.add(session.id)
        backend._speaker.append(_PCM * 100)
        result = await backend.cancel_audio(session)
        assert result is True
        assert backend.is_playing(session) is False
        assert backend._speaker.buffered_bytes == 0  # what was queued never plays
        sd.stop.assert_not_called()

    async def test_cancel_audio_cancels_playback_task(self) -> None:
        backend, sd = _make_backend()
        session = await backend.connect("room-1", "user-1", "voice-1")

        mock_task = MagicMock()
        backend._playing_sessions.add(session.id)
        backend._playback_tasks[session.id] = mock_task

        result = await backend.cancel_audio(session)
        assert result is True
        mock_task.cancel.assert_called_once()
        assert session.id not in backend._playback_tasks


# ---------------------------------------------------------------------------
# Transcription logging
# ---------------------------------------------------------------------------


class TestLocalAudioTranscription:
    async def test_send_transcription_logs_no_words_above_debug(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The backend has no UI: it logs each transcription, its length at
        INFO and its words at DEBUG through redact() (RMK-2589); it logged
        the words at INFO."""
        backend, _ = _make_backend()
        session = await backend.connect("room-1", "user-1", "voice-1")
        with caplog.at_level(logging.DEBUG, logger="roomkit.voice"):
            await backend.send_transcription(session, "Hello Zanzibar", "user")
            await backend.send_transcription(session, "Hi there!", "assistant")

        shown = [(r.levelname, r.getMessage()) for r in caplog.records]
        assert ("INFO", "[User] transcription (14 chars)") in shown
        assert ("INFO", "[Assistant] transcription (9 chars)") in shown
        assert not [m for level, m in shown if level != "DEBUG" and "Zanzibar" in m]


# ---------------------------------------------------------------------------
# Lazy loader
# ---------------------------------------------------------------------------


class TestLocalAudioLazyLoader:
    def test_get_local_audio_backend_returns_class(self) -> None:
        sd = _mock_sounddevice()
        with patch.dict("sys.modules", {"sounddevice": sd}):
            from roomkit.voice import get_local_audio_backend
            from roomkit.voice.backends.local import LocalAudioBackend

            cls = get_local_audio_backend()
            assert cls is LocalAudioBackend


# ---------------------------------------------------------------------------
# Realtime speaker prebuffer (priming state machine)
# ---------------------------------------------------------------------------


async def _rt_backend(**kwargs):
    """LocalAudioBackend in realtime mode (accepted session, mocked stream)."""
    backend, _ = _make_backend(output_sample_rate=24000, block_duration_ms=20, **kwargs)
    session = await backend.connect("room-1", "user-1", "voice-1")
    await backend.accept(session, None)
    return backend, session


class TestRealtimePrebuffer:
    """Default prebuffer: 120ms = 5760 bytes; one block = 960 bytes."""

    async def test_priming_holds_silence_below_prebuffer(self) -> None:
        backend, session = await _rt_backend()
        await backend.send_audio(session, _PCM * (2880 // 2))  # 60ms < 120ms
        assert _drain_block(backend) == b"\x00" * _BLOCK
        assert backend._speaker.buffered_bytes == 2880  # nothing consumed

    async def test_priming_releases_at_prebuffer_threshold(self) -> None:
        backend, session = await _rt_backend()
        await backend.send_audio(session, _PCM * (5760 // 2))  # exactly 120ms
        # Drain starts in the same callback as the release — no wasted block.
        assert _drain_block(backend) == _PCM * (_BLOCK // 2)
        assert backend._speaker.buffered_bytes == 5760 - _BLOCK

    async def test_short_response_drains_on_end_of_response(self) -> None:
        backend, session = await _rt_backend()
        await backend.send_audio(session, _PCM * 400)  # 800B, far below prebuffer
        assert _drain_block(backend) == b"\x00" * _BLOCK  # still priming
        backend.end_of_response(session)
        out = _drain_block(backend)
        assert out[:800] == _PCM * 400
        assert out[800:] == b"\x00" * (_BLOCK - 800)
        assert backend.rt_underruns == 0  # clean end, not starvation
        assert backend._speaker._response_complete is False  # consumed by the drain

    async def test_end_of_response_noop_while_draining(self) -> None:
        backend, session = await _rt_backend()
        await backend.send_audio(session, _PCM * (5760 * 2 // 2))
        assert _drain_block(backend) == _PCM * (_BLOCK // 2)
        backend.end_of_response(session)
        # Mid-drain the flag changes nothing — audio keeps flowing normally.
        assert _drain_block(backend) == _PCM * (_BLOCK // 2)

    async def test_underrun_counts_and_reprimes(self) -> None:
        backend, session = await _rt_backend()
        await backend.send_audio(session, _PCM * (5760 // 2))
        for _ in range(6):  # 5760 / 960 = 6 full blocks
            _drain_block(backend)
        assert backend.rt_underruns == 0
        _drain_block(backend)  # starved mid-response (no end_of_response)
        assert backend.rt_underruns == 1
        # Re-primed: a sub-prebuffer append stays silent again.
        await backend.send_audio(session, _PCM * (_BLOCK // 2))
        assert _drain_block(backend) == b"\x00" * _BLOCK

    async def test_clean_end_no_underrun(self) -> None:
        backend, session = await _rt_backend()
        await backend.send_audio(session, _PCM * (5760 // 2))
        backend.end_of_response(session)
        for _ in range(7):  # 6 audio blocks + 1 exhaustion block
            _drain_block(backend)
        assert backend.rt_underruns == 0

    async def test_interrupt_during_priming_discards_partial(self) -> None:
        backend, session = await _rt_backend()
        await backend.send_audio(session, _PCM * (2880 // 2))
        backend.interrupt(session)
        assert backend._speaker.buffered_bytes == 0
        assert _drain_block(backend) == b"\x00" * _BLOCK
        # First append clears the interrupt flag but must re-prime from zero.
        await backend.send_audio(session, _PCM * (_BLOCK // 2))
        assert backend._speaker._interrupted is False
        assert _drain_block(backend) == b"\x00" * _BLOCK
        assert backend._speaker.buffered_bytes == _BLOCK

    async def test_interrupt_leaves_the_aec_running(self) -> None:
        """A cut response: the device and the room still sound, and the next
        response comes; the canceller keeps its timeline and its filter."""
        aec = MagicMock()
        backend, session = await _rt_backend(
            input_sample_rate=24000,
            rt_prebuffer_ms=0,
            aec=aec,
            mute_mic_during_playback=False,
        )
        await backend.send_audio(session, _PCM * (_BLOCK // 2))
        _drain_block(backend)
        assert session.id in backend._aec_active_sessions

        backend.interrupt(session)
        for _ in range(50):
            _drain_block(backend)

        assert session.id in backend._aec_active_sessions
        assert all(c.args[1] is True for c in aec.set_stream_active.call_args_list)
        aec.reset.assert_not_called()

    async def test_stale_end_of_response_ignored_after_interrupt(self) -> None:
        backend, session = await _rt_backend()
        backend.interrupt(session)
        backend.end_of_response(session)  # Gemini fires response_end on barge-in
        assert backend._speaker._response_complete is False
        await backend.send_audio(session, _PCM * (_BLOCK // 2))
        # Without the guard, the stale EOR would release this audio early.
        assert _drain_block(backend) == b"\x00" * _BLOCK

    async def test_prime_idle_valve_flushes_partial_buffer(self) -> None:
        backend, session = await _rt_backend()
        await backend.send_audio(session, _PCM * 400)  # 800B, EOR never arrives
        for _ in range(5):  # the idle valve: 100ms / 20ms = 5 blocks
            assert _drain_block(backend) == b"\x00" * _BLOCK
        out = _drain_block(backend)  # valve fires after ~100ms of priming
        assert out[:800] == _PCM * 400

    async def test_accept_after_disconnect_replays(self) -> None:
        backend, session = await _rt_backend()
        await backend.disconnect(session)
        session2 = await backend.connect("room-1", "user-2", "voice-1")
        await backend.accept(session2, None)
        await backend.send_audio(session2, _PCM * (_BLOCK // 2))
        # _rt_closing used to persist across sessions and drop everything.
        assert backend._speaker.buffered_bytes == _BLOCK

    async def test_priming_idle_releases_half_duplex_mute(self) -> None:
        backend, session = await _rt_backend()  # mute_mic_during_playback=True
        await backend.send_audio(session, _PCM * (5760 // 2))
        backend.end_of_response(session)
        for _ in range(8):  # full drain + idle priming callback
            _drain_block(backend)
        assert backend._playing_sessions == set()

    async def test_prebuffer_zero_plays_first_byte(self) -> None:
        backend, session = await _rt_backend(rt_prebuffer_ms=0)
        await backend.send_audio(session, _PCM * 100)  # 200B, tiny
        out = _drain_block(backend)
        assert out[:200] == _PCM * 100  # no priming: plays from the first byte

    async def test_realtime_speaker_buffer_is_bounded(self) -> None:
        backend, session = await _rt_backend()
        backend._speaker._max_bytes = 4

        await backend.send_audio(session, b"123456")

        assert backend._speaker.buffered_bytes == 4
        assert list(backend._speaker._queue) == [b"1234"]
        assert backend._rt_dropped_bytes == 2

    async def test_failed_aec_activation_is_retried(self) -> None:
        aec = MagicMock()
        aec.set_stream_active.side_effect = [RuntimeError("transient"), None]
        backend, session = await _rt_backend(
            input_sample_rate=24000,
            rt_prebuffer_ms=0,
            aec=aec,
            mute_mic_during_playback=False,
        )
        assert session.id not in backend._aec_active_sessions  # failed at capture start

        await backend.send_audio(session, _PCM * (_BLOCK // 2))
        _drain_block(backend)  # retried when a response plays

        assert session.id in backend._aec_active_sessions
        assert aec.set_stream_active.call_count == 2


class TestContinuousPlayedCallbacks:
    """Played callbacks fire on every block — silence included.

    The playback-time AEC reference is wired through on_audio_played;
    skipping silent blocks desyncs the reference timeline from the real
    speaker output and forces AEC3 delay re-estimation at every gap.
    """

    async def test_played_callbacks_fire_on_idle_silence(self) -> None:
        backend, _session = await _rt_backend()
        played: list[bytes] = []
        backend.on_audio_played(lambda s, f: played.append(f.data))
        assert _drain_block(backend) == b"\x00" * _BLOCK  # idle, nothing queued
        assert played == [b"\x00" * _BLOCK]

    async def test_played_callback_reports_provider_bytes_not_filler_silence(self) -> None:
        backend, session = await _rt_backend(rt_prebuffer_ms=0)
        frames: list[AudioFrame] = []
        backend.on_audio_played(lambda _session, frame: frames.append(frame))
        await backend.send_audio(session, _PCM * 100)  # 200 provider bytes

        _drain_block(backend)

        assert frames[0].metadata["played_bytes"] == 200
        assert frames[0].data[200:] == b"\x00" * (_BLOCK - 200)

    async def test_played_callbacks_fire_during_priming_and_interrupt(self) -> None:
        backend, session = await _rt_backend()
        played: list[bytes] = []
        backend.on_audio_played(lambda s, f: played.append(f.data))
        await backend.send_audio(session, _PCM * (2880 // 2))  # sub-prebuffer
        _drain_block(backend)  # priming hold
        backend.interrupt(session)
        _drain_block(backend)  # interrupted mute
        assert played == [b"\x00" * _BLOCK, b"\x00" * _BLOCK]

    async def test_empty_response_still_signals_playback_end(self) -> None:
        """A response_start without audio still ends its playback, and the
        silence after it is reported as the reference that goes on."""
        backend, session = await _rt_backend()
        frames: list[AudioFrame] = []
        backend.on_audio_played(lambda _session, frame: frames.append(frame))

        backend.end_of_response(session)
        _drain_block(backend)
        _drain_block(backend)

        assert [f.metadata["playback_ended"] for f in frames] == [True, False]
        assert all(f.metadata["reference_continues"] for f in frames)

    async def test_transport_aec_reference_is_every_block_from_capture_start(self) -> None:
        aec = MagicMock()
        backend, _ = _make_backend(
            input_sample_rate=24000,
            output_sample_rate=24000,
            block_duration_ms=20,
            rt_prebuffer_ms=0,
            aec=aec,
            mute_mic_during_playback=False,
        )
        session = await backend.connect("room-1", "user-1", "voice-1")
        await backend.accept(session, None)
        _drain_block(backend)  # idle silence before any response: capture advances
        assert aec.feed_reference.call_count == 1
        await backend.send_audio(session, _PCM * (_BLOCK // 2))
        _drain_block(backend)  # real audio
        assert aec.feed_reference.call_count == 2
        aec.set_stream_active.assert_called_with(session.id, True)

        _drain_block(backend)  # mid-response underrun
        assert aec.feed_reference.call_count == 3
        silence_frame = aec.feed_reference.call_args_list[-1].args[0]
        assert silence_frame.data == b"\x00" * _BLOCK

        backend.end_of_response(session)
        for _ in range(50):
            _drain_block(backend)

        aec.reset.assert_not_called()
        assert all(c.args[1] is True for c in aec.set_stream_active.call_args_list)


class _CountingAEC:
    """A canceller's two timelines: it compares the nth captured sample with the
    nth of the reference, wherever either lost audio."""

    stream_delay_ms = 0

    def __init__(self) -> None:
        self.captured = b""
        self.reference = b""

    def feed_reference(self, frame, stream) -> None:
        self.reference += frame.data

    def process(self, frame, stream):
        self.captured += frame.data
        return frame

    def reset(self, stream: str) -> None:
        self.captured = self.reference = b""

    def set_stream_delay_ms(self, delay_ms: int) -> None: ...

    def set_stream_active(self, stream: str, active: bool) -> None: ...

    def sounds_at(self, block: int) -> bool:
        at = block * 640
        return any(self.reference[at : at + 2]) and any(self.captured[at : at + 2])

    def delay_at(self, block: int) -> int:
        """How much later the reference's sample was played than the captured one."""
        at = block * 640
        return int.from_bytes(self.reference[at : at + 2], "little") - int.from_bytes(
            self.captured[at : at + 2], "little"
        )


class TestReferenceUnderHolds:
    """Python held, neither device loses audio and the echo delay holds still; a
    loss a device reports is skipped on the other side."""

    async def _run(self, monkeypatch, holds: dict[int, int]) -> _CountingAEC:
        """Four seconds of numbered samples played and heard back at once, the
        microphone's blocks coming by its own periods. *holds*: at which tick of
        10 ms Python is held, for how many."""
        from roomkit.voice import _device_clock, _mic_stream
        from roomkit.voice.backends import _speaker_stream

        now = [100.0]
        for module in (_device_clock, _mic_stream, _speaker_stream):
            monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now[0]))
        for stream in (_mic_stream.MicStream, _speaker_stream.SpeakerStream):
            monkeypatch.setattr(stream, "start", lambda self: None)
        aec = _CountingAEC()
        backend, _ = _make_backend(
            input_sample_rate=16000, output_sample_rate=16000, aec=aec, rt_prebuffer_ms=0
        )
        backend.on_audio_received(lambda session, frame: None)
        session = await backend.connect("r", "u", "v")
        await backend.start_listening(session)
        mic, speaker = backend._input_streams[session.id], backend._speaker._stream
        pcm = b"".join(n.to_bytes(2, "little") for n in range(1, 60000))
        period, captured, held = 23.2, 0, 0
        for tick in range(400):
            now[0] = 100 + tick / 100
            speaker._stream.play(160)
            if tick == 60:
                backend._speaker.append(pcm)
            heard = speaker._stream.played
            while (captured // 20 + 1) * 20 <= int(tick * 10 / period) * period:
                block = bytes(heard[captured * 32 : captured * 32 + 640])
                if len(mic._stream.held) >= 4096 * 2:
                    mic._stream.overflowed = True
                else:
                    mic._stream.held += block
                captured += 20
            held = max(held - 1, holds.get(tick, 0))
            if not held:
                speaker.poll()
                mic.poll()
        return aec

    @pytest.mark.parametrize(
        "holds",
        [
            pytest.param({}, id="never held"),
            pytest.param({t: 7 for t in range(100, 380, 40)}, id="70 ms, seven times"),
            pytest.param({150: 15}, id="150 ms: the speaker runs dry"),
            pytest.param({150: 45}, id="450 ms: both lose audio"),
        ],
    )
    async def test_the_echo_delay_holds_still(self, monkeypatch, holds: dict[int, int]) -> None:
        aec = await self._run(monkeypatch, holds)
        blocks = len(aec.captured) // 640
        delays = [aec.delay_at(n) for n in range(45, blocks) if aec.sounds_at(n)]
        assert len(delays) > 60
        steps = [abs(b - a) for a, b in pairwise(delays)]
        if any(ticks > 8 for ticks in holds.values()):
            # A loss is dated anew, within the microphone's period.
            assert max(delays) - min(delays) <= 400
            steps = steps[-30:]
        # A drift may be followed, one sample at a time: a step costs the echo.
        assert max(steps) <= 1
        assert sum(steps) <= 8


# ---------------------------------------------------------------------------
# Shared capture source (RFC 12.12)
# ---------------------------------------------------------------------------


def _make_backend_with_source(source, **kwargs):
    """Create a LocalAudioBackend bound to a shared capture source."""
    sd = _mock_sounddevice()
    with patch.dict("sys.modules", {"sounddevice": sd}):
        from roomkit.voice.backends.local import LocalAudioBackend

        backend = LocalAudioBackend(source=source, **kwargs)
        backend._sd = sd
        return backend, sd


class TestSharedCaptureSource:
    async def test_no_device_stream_is_opened(self) -> None:
        """The source owns the device; the backend only subscribes to it."""
        source = MockCaptureSource()
        source.start()
        backend, sd = _make_backend_with_source(source)
        opened = []
        sd.RawInputStream = lambda **kw: opened.append(kw) or MagicMock()

        session = await backend.connect("room-1", "user-1", "voice-1")
        await backend.start_listening(session)

        assert opened == []
        assert backend._input_streams == {}
        assert session.id in backend._subscriptions

    async def test_frames_reach_on_audio_received(self) -> None:
        source = MockCaptureSource()
        source.start()
        backend, _ = _make_backend_with_source(source)

        received: list[AudioFrame] = []
        backend.on_audio_received(lambda s, f: received.append(f))

        session = await backend.connect("room-1", "user-1", "voice-1")
        await backend.start_listening(session)
        sent = source.feed_blocks(2)
        await asyncio.sleep(0.01)

        assert [f.data for f in received] == sent

    async def test_the_backlog_mark_is_read_from_session_metadata(self) -> None:
        source = MockCaptureSource()
        source.start()
        backend, _ = _make_backend_with_source(source)

        received: list[AudioFrame] = []
        backend.on_audio_received(lambda s, f: received.append(f))

        mark = source.mark()
        phrase = source.feed_blocks(3, fill=10)

        session = await backend.connect(
            "room-1", "user-1", "voice-1", metadata={"capture_since": mark}
        )
        await backend.start_listening(session)
        await asyncio.sleep(0.01)

        assert [f.data for f in received] == phrase

    async def test_mute_still_applies_per_session(self) -> None:
        source = MockCaptureSource()
        source.start()
        backend, _ = _make_backend_with_source(source)

        received: list[AudioFrame] = []
        backend.on_audio_received(lambda s, f: received.append(f))

        session = await backend.connect("room-1", "user-1", "voice-1")
        await backend.start_listening(session)
        backend.set_input_muted(session, True)
        source.feed_blocks(2)
        await asyncio.sleep(0.01)

        assert received == []

        backend.set_input_muted(session, False)
        sent = source.feed_blocks(1, fill=5)
        await asyncio.sleep(0.01)
        assert [f.data for f in received] == sent

    async def test_gating_still_applies_per_session(self) -> None:
        source = MockCaptureSource()
        source.start()
        backend, _ = _make_backend_with_source(source)

        received: list[AudioFrame] = []
        backend.on_audio_received(lambda s, f: received.append(f))

        session = await backend.connect("room-1", "user-1", "voice-1")
        await backend.start_listening(session)
        backend.set_input_gated(session, True)
        source.feed_blocks(2)
        await asyncio.sleep(0.01)

        assert received == []

    async def test_aec_still_processes_each_frame(self) -> None:
        source = MockCaptureSource()
        source.start()
        aec = MagicMock()
        aec.process.side_effect = lambda frame, sid: frame
        backend, _ = _make_backend_with_source(source, aec=aec)

        backend.on_audio_received(lambda s, f: None)
        session = await backend.connect("room-1", "user-1", "voice-1")
        await backend.start_listening(session)
        source.feed_blocks(2)
        await asyncio.sleep(0.01)

        assert aec.process.call_count == 2
        assert aec.process.call_args.args[1] == session.id

    async def test_stop_listening_unsubscribes_without_stopping_the_source(self) -> None:
        source = MockCaptureSource()
        source.start()
        backend, _ = _make_backend_with_source(source)

        received: list[AudioFrame] = []
        backend.on_audio_received(lambda s, f: received.append(f))

        session = await backend.connect("room-1", "user-1", "voice-1")
        await backend.start_listening(session)
        await backend.stop_listening(session)
        source.feed_blocks(2)
        await asyncio.sleep(0.01)

        assert received == []
        assert backend._subscriptions == {}
        assert source.started is True

    async def test_closing_the_backend_leaves_the_source_running(self) -> None:
        """The source's lifecycle belongs to whoever created it."""
        source = MockCaptureSource()
        source.start()
        backend, _ = _make_backend_with_source(source)

        session = await backend.connect("room-1", "user-1", "voice-1")
        await backend.start_listening(session)
        await backend.close()

        assert source.started is True

    async def test_starting_twice_is_refused(self) -> None:
        source = MockCaptureSource()
        source.start()
        backend, _ = _make_backend_with_source(source)

        session = await backend.connect("room-1", "user-1", "voice-1")
        await backend.start_listening(session)
        await backend.start_listening(session)

        assert len(backend._subscriptions) == 1

    async def test_two_sessions_share_one_source(self) -> None:
        source = MockCaptureSource()
        source.start()
        backend, _ = _make_backend_with_source(source)

        received: list[str] = []
        backend.on_audio_received(lambda s, f: received.append(s.id))

        first = await backend.connect("room-1", "user-1", "voice-1")
        second = await backend.connect("room-2", "user-2", "voice-1")
        await backend.start_listening(first)
        await backend.start_listening(second)
        source.feed_blocks(1)
        await asyncio.sleep(0.01)

        assert sorted(received) == sorted([first.id, second.id])

    def test_the_source_owns_the_input_format(self) -> None:
        source = MockCaptureSource(sample_rate=48000, channels=2, block_duration_ms=10)
        backend, _ = _make_backend_with_source(source)

        assert backend._input_sample_rate == 48000
        assert backend._channels == 2
        assert backend._block_duration_ms == 10

    def test_a_contradicting_format_argument_is_rejected(self) -> None:
        source = MockCaptureSource(sample_rate=48000)
        with pytest.raises(ValueError, match="conflicts with the capture source"):
            _make_backend_with_source(source, input_sample_rate=16000)

    def test_a_matching_format_argument_is_accepted(self) -> None:
        source = MockCaptureSource(sample_rate=48000)
        backend, _ = _make_backend_with_source(source, input_sample_rate=48000)
        assert backend._input_sample_rate == 48000

    def test_without_a_source_the_defaults_are_unchanged(self) -> None:
        backend, _ = _make_backend()
        assert backend._input_sample_rate == 16000
        assert backend._channels == 1
        assert backend._block_duration_ms == 20
        assert backend._source is None


class TestLocalAudioTTSStreamFailure:
    """A failure of the TTS stream reaches the caller; the device's own stays here (RMK-448)."""

    async def test_a_failing_stream_reaches_the_caller(self) -> None:
        backend, sd = _make_backend()
        sd.RawOutputStream = lambda **kwargs: MagicMock(latency=0.0)
        session = await backend.connect("room-1", "user-1", "voice-1")

        async def audio_gen():
            yield AudioChunk(data=b"\x00\x01\x00\x02")
            raise RuntimeError("tts down")

        with pytest.raises(RuntimeError, match="tts down"):
            await backend.send_audio(session, audio_gen())

        assert backend._speaker.buffered_bytes == 0  # what was queued never plays
        assert backend.is_playing(session) is False

    async def test_a_device_failure_is_still_absorbed(self, caplog) -> None:
        backend, sd = _make_backend()
        sd.RawOutputStream = MagicMock(side_effect=OSError("no output device"))
        session = await backend.connect("room-1", "user-1", "voice-1")

        async def audio_gen():
            yield AudioChunk(data=b"\x00\x01\x00\x02")

        await backend.send_audio(session, audio_gen())

        assert "no output device" in caplog.text


class TestRealtimePipelineAecBetweenResponses:
    """RFC §12.3.4: a pipeline AEC runs on the silence played between responses.

    Bypassed at a response's end, WebRTC AEC3 dropped that silent reference
    while capture ran on, and came back at the next response with its
    timelines out of step: the echo it left read as the user speaking, and the
    provider cut its own reply.
    """

    async def test_the_pipeline_aec_stays_active_after_a_response(self) -> None:
        from roomkit.channels.realtime_voice import RealtimeVoiceChannel
        from roomkit.voice.pipeline.aec.mock import MockAECProvider
        from roomkit.voice.pipeline.config import AudioPipelineConfig
        from roomkit.voice.realtime.mock import MockRealtimeProvider

        backend, _ = _make_backend(
            input_sample_rate=24000,
            output_sample_rate=24000,
            block_duration_ms=20,
            rt_prebuffer_ms=0,
        )
        provider = MockRealtimeProvider()
        aec = MockAECProvider()
        channel = RealtimeVoiceChannel(
            "rt",
            provider=provider,
            transport=backend,
            input_sample_rate=24000,
            output_sample_rate=24000,
            pipeline=AudioPipelineConfig(aec=aec),
        )
        session = await channel.start_session("room-1", "user-1", None)
        ended: list[bool] = []
        backend.on_audio_played(lambda _s, frame: ended.append(frame.metadata["playback_ended"]))
        try:
            await provider.simulate_response_start(session)
            await provider.simulate_audio(session, _PCM * (_BLOCK // 2))
            await provider.simulate_response_end(session)
            for _ in range(10):
                await asyncio.sleep(0.01)
                _drain_block(backend)
                if True in ended:
                    break
            assert True in ended  # the response has played to its end

            fed = len(aec.reference_frames)
            _drain_block(backend)  # the silence after it

            assert len(aec.reference_frames) == fed + 1
            assert aec.active_changes == [(session.id, True)]
        finally:
            await channel.close()
            await backend.close()


# ---------------------------------------------------------------------------
# Audio focus (RFC §12.13)
# ---------------------------------------------------------------------------


class _WatchedDucking:
    """A ducking provider that notes what the backend had open when it was called."""

    def __init__(self, backend_ref: list, *, fail_lower: bool = False) -> None:
        from roomkit.voice.focus import MockDuckingProvider

        open_at_lowering: list[tuple[bool, bool]] = []

        class Provider(MockDuckingProvider):
            async def lower(self, level_db: float, fade_ms: int) -> None:
                backend = backend_ref[0]
                open_at_lowering.append((bool(backend._input_streams), backend._speaker.is_open))
                await super().lower(level_db, fade_ms)

        self.open_at_lowering = open_at_lowering
        self.provider = Provider(fail_lower=fail_lower)


def _focused_backend(*, fail_lower: bool = False, **kwargs):
    from roomkit.voice.focus import AudioFocus

    ref: list = []
    watched = _WatchedDucking(ref, fail_lower=fail_lower)
    focus = AudioFocus(watched.provider)
    backend, sd = _make_backend(audio_focus=focus, **kwargs)
    ref.append(backend)
    return backend, focus, watched


class TestLocalAudioFocus:
    async def test_a_session_holds_the_focus_from_connect_until_disconnect(self) -> None:
        backend, focus, watched = _focused_backend()
        session = await backend.connect("room-1", "user-1", "voice-1")
        assert focus.holders == [session.id]
        assert focus.lowered

        await backend.start_listening(session)
        await backend.disconnect(session)

        assert focus.holders == []
        assert not focus.lowered
        assert [call[0] for call in watched.provider.calls] == ["lower", "restore"]

    async def test_the_others_are_lowered_before_the_capture_starts(self) -> None:
        backend, _, watched = _focused_backend()
        session = await backend.connect("room-1", "user-1", "voice-1")
        await backend.start_listening(session)
        assert watched.open_at_lowering == [(False, False)]

    async def test_a_realtime_session_is_lowered_before_its_speaker_and_capture_open(
        self,
    ) -> None:
        from roomkit.voice.base import VoiceSession

        backend, focus, watched = _focused_backend()
        session = VoiceSession(
            id="rt-1", room_id="room-1", participant_id="user-1", channel_id="voice-1"
        )
        await backend.accept(session, None)
        assert focus.holders == ["rt-1"]
        assert watched.open_at_lowering == [(False, False)]
        await backend.disconnect(session)
        assert focus.holders == []

    async def test_a_realtime_session_that_fails_to_open_holds_nothing(self) -> None:
        from roomkit.voice.base import VoiceSession

        backend, focus, watched = _focused_backend()
        backend._open_speaker = MagicMock(side_effect=OSError("no output device"))
        session = VoiceSession(
            id="rt-1", room_id="room-1", participant_id="user-1", channel_id="voice-1"
        )
        with pytest.raises(OSError, match="no output device"):
            await backend.accept(session, None)
        assert focus.holders == []
        assert [call[0] for call in watched.provider.calls] == ["lower", "restore"]

    async def test_a_failed_opening_keeps_the_others_lowered_for_the_wake_word(self) -> None:
        from roomkit.voice.base import VoiceSession

        backend, focus, watched = _focused_backend()
        assert await focus.request("wake-word")
        backend._open_speaker = MagicMock(side_effect=OSError("no output device"))
        session = VoiceSession(
            id="rt-1", room_id="room-1", participant_id="user-1", channel_id="voice-1"
        )
        with pytest.raises(OSError, match="no output device"):
            await backend.accept(session, None)
        assert focus.holders == ["wake-word"]
        assert focus.lowered
        await focus.abandon("wake-word")
        assert [call[0] for call in watched.provider.calls] == ["lower", "restore"]

    async def test_a_failed_second_opening_keeps_the_open_session_s_hold(self) -> None:
        from roomkit.voice.base import VoiceSession

        backend, focus, watched = _focused_backend()
        session = VoiceSession(
            id="rt-1", room_id="room-1", participant_id="user-1", channel_id="voice-1"
        )
        await backend.accept(session, None)
        backend._open_speaker = MagicMock(side_effect=OSError("no output device"))
        with pytest.raises(OSError, match="no output device"):
            await backend.accept(session, None)
        assert focus.holders == ["rt-1"]
        assert [call[0] for call in watched.provider.calls] == ["lower"]
        await backend.disconnect(session)
        assert [call[0] for call in watched.provider.calls] == ["lower", "restore"]

    async def test_close_releases_every_session_s_hold(self) -> None:
        backend, focus, watched = _focused_backend()
        await backend.connect("room-1", "user-1", "voice-1")
        await backend.connect("room-1", "user-2", "voice-1")
        assert len(focus.holders) == 2
        await backend.close()
        assert focus.holders == []
        assert [call[0] for call in watched.provider.calls] == ["lower", "restore"]

    async def test_a_failed_lowering_fails_no_session(self) -> None:
        backend, focus, _ = _focused_backend(fail_lower=True)
        session = await backend.connect("room-1", "user-1", "voice-1")
        assert session.state == VoiceSessionState.ACTIVE
        assert focus.holders == [session.id]
        assert not focus.lowered
        assert focus.error == "mock lowering refused"

    async def test_a_disconnect_that_fails_still_releases_the_hold(self) -> None:
        backend, focus, _ = _focused_backend()
        session = await backend.connect("room-1", "user-1", "voice-1")
        backend.stop_listening = MagicMock(side_effect=RuntimeError("stuck"))
        with pytest.raises(RuntimeError, match="stuck"):
            await backend.disconnect(session)
        assert focus.holders == []

    async def test_without_a_focus_nothing_is_lowered(self) -> None:
        backend, _ = _make_backend()
        session = await backend.connect("room-1", "user-1", "voice-1")
        await backend.disconnect(session)
        assert backend._focus is None
