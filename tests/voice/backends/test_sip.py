"""Tests for the SIP voice backend."""

from __future__ import annotations

import asyncio
import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from roomkit.voice.audio_frame import AudioFrame
from roomkit.voice.backends._sip_types import SIPSessionState, is_usable_rtp_address
from roomkit.voice.base import AudioChunk, VoiceCapability, VoiceSession, VoiceSessionState
from roomkit.voice.pipeline.dtmf.base import DTMFEvent

# ---------------------------------------------------------------------------
# Helpers — mock aiosipua objects
# ---------------------------------------------------------------------------

BASIC_SDP_OFFER = (
    "v=0\r\n"
    "o=- 1234 1234 IN IP4 10.0.0.1\r\n"
    "s=-\r\n"
    "c=IN IP4 10.0.0.1\r\n"
    "t=0 0\r\n"
    "m=audio 20000 RTP/AVP 0 8 101\r\n"
    "a=rtpmap:0 PCMU/8000\r\n"
    "a=rtpmap:8 PCMA/8000\r\n"
    "a=rtpmap:101 telephone-event/8000\r\n"
    "a=fmtp:101 0-16\r\n"
    "a=ptime:20\r\n"
    "a=sendrecv\r\n"
)


def _make_mock_sdp_offer() -> MagicMock:
    """A mock SDP offer with audio at 10.0.0.1:20000."""
    offer = MagicMock()
    offer.rtp_address = ("10.0.0.1", 20000)
    offer.audio = MagicMock()
    offer.audio.codecs = [
        MagicMock(payload_type=0, clock_rate=8000),
        MagicMock(payload_type=8, clock_rate=8000),
    ]
    return offer


def _make_mock_call_session() -> MagicMock:
    """A mock CallSession (aiosipua.rtp_bridge.CallSession)."""
    session = MagicMock()
    session.sdp_answer = MagicMock()
    session.chosen_payload_type = 0
    session.remote_addr = ("10.0.0.1", 20000)
    session.codec_sample_rate = 8000
    session.clock_rate = 8000
    session.on_audio = None
    session.on_dtmf = None
    session.start = AsyncMock()
    session.close = AsyncMock()
    session.send_audio_pcm = MagicMock()
    session.stats = {}
    return session


def _make_mock_incoming_call(
    *,
    call_id: str = "test-call-1",
    caller: str = "sip:alice@example.com",
    callee: str = "sip:bob@example.com",
    sdp_offer: Any = None,
    room_id: str | None = "room-42",
    session_id: str | None = "sess-001",
    x_headers: dict[str, str] | None = None,
) -> MagicMock:
    """A mock IncomingCall."""
    call = MagicMock()
    call.call_id = call_id
    call.caller = caller
    call.callee = callee
    call.sdp_offer = sdp_offer if sdp_offer is not None else _make_mock_sdp_offer()
    call.room_id = room_id
    call.session_id = session_id
    call.x_headers = x_headers or {"X-Room-ID": "room-42", "X-Session-ID": "sess-001"}
    call.source_addr = ("10.0.0.1", 5060)
    call.dialog = MagicMock()
    call.dialog.state = MagicMock()
    call.dialog.state.value = "confirmed"
    call.ringing = MagicMock()
    call.accept = MagicMock()
    call.reject = MagicMock()
    return call


def _make_mock_aiosipua_module() -> MagicMock:
    """Mock the aiosipua module."""
    mod = MagicMock()
    # UdpSipTransport
    mod.UdpSipTransport.return_value = MagicMock()
    mod.UdpSipTransport.return_value.start = AsyncMock()
    mod.UdpSipTransport.return_value.stop = AsyncMock()
    mod.UdpSipTransport.return_value.local_addr = ("0.0.0.0", 5060)
    # SipUAS
    mock_uas = MagicMock()
    mock_uas.start = AsyncMock()
    mock_uas.stop = AsyncMock()
    mock_uas.on_invite = None
    mock_uas.on_bye = None
    mod.SipUAS.return_value = mock_uas
    # SipUAC
    mock_uac = MagicMock()
    mod.SipUAC.return_value = mock_uac
    # DialogState
    mod.DialogState = MagicMock()
    mod.DialogState.CONFIRMED = "confirmed"
    return mod


def _make_mock_rtp_bridge_module(call_session: MagicMock | None = None) -> MagicMock:
    """Mock the aiosipua.rtp_bridge module."""
    mod = MagicMock()
    if call_session is None:
        call_session = _make_mock_call_session()
    mod.CallSession.return_value = call_session
    return mod


async def _chunks_from_bytes(data: bytes, chunk_size: int = 320) -> Any:
    """Yield AudioChunks from a bytes buffer."""
    offset = 0
    while offset < len(data):
        yield AudioChunk(data=data[offset : offset + chunk_size], sample_rate=8000)
        offset += chunk_size
        await asyncio.sleep(0)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_call_session() -> MagicMock:
    return _make_mock_call_session()


@pytest.fixture
def mock_aiosipua() -> MagicMock:
    return _make_mock_aiosipua_module()


@pytest.fixture
def mock_rtp_bridge(mock_call_session: MagicMock) -> MagicMock:
    return _make_mock_rtp_bridge_module(mock_call_session)


@pytest.fixture
def backend(mock_aiosipua: MagicMock, mock_rtp_bridge: MagicMock) -> Any:
    """Return a SIPVoiceBackend with mocked aiosipua."""
    with (
        patch("roomkit.voice.backends.sip.import_aiosipua", return_value=mock_aiosipua),
        patch(
            "roomkit.voice.backends.sip.import_rtp_bridge",
            return_value=mock_rtp_bridge,
        ),
    ):
        from roomkit.voice.backends.sip import SIPVoiceBackend

        b = SIPVoiceBackend(
            local_sip_addr=("0.0.0.0", 5060),
            local_rtp_ip="10.0.0.5",
            rtp_port_start=10000,
            rtp_port_end=20000,
        )
    return b


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSIPVoiceBackendInit:
    def test_name(self, backend: Any) -> None:
        assert backend.name == "SIP"

    def test_capabilities(self, backend: Any) -> None:
        assert VoiceCapability.DTMF_SIGNALING in backend.capabilities
        assert VoiceCapability.INTERRUPTION in backend.capabilities

    def test_stores_config(self, backend: Any) -> None:
        assert backend._local_sip_addr == ("0.0.0.0", 5060)
        assert backend._local_rtp_ip == "10.0.0.5"
        assert backend._rtp_port_start == 10000
        assert backend._rtp_port_end == 20000
        assert backend._supported_codecs == [9, 0, 8]
        assert backend._dtmf_payload_type == 101

    def test_default_codecs(self, backend: Any) -> None:
        assert backend._supported_codecs == [9, 0, 8]


class TestPacerTuning:
    """pacer_prebuffer_ms / pacer_jitter_headroom_ms flow into the pacer."""

    @pytest.fixture
    def tuned_backend(self, mock_aiosipua: MagicMock, mock_rtp_bridge: MagicMock) -> Any:
        with (
            patch("roomkit.voice.backends.sip.import_aiosipua", return_value=mock_aiosipua),
            patch(
                "roomkit.voice.backends.sip.import_rtp_bridge",
                return_value=mock_rtp_bridge,
            ),
        ):
            from roomkit.voice.backends.sip import SIPVoiceBackend

            return SIPVoiceBackend(
                local_sip_addr=("0.0.0.0", 5060),
                local_rtp_ip="10.0.0.5",
                pacer_prebuffer_ms=120,
                pacer_jitter_headroom_ms=100,
            )

    def test_defaults_preserved(self, backend: Any) -> None:
        assert backend._pacer_prebuffer_ms == 80
        assert backend._pacer_jitter_headroom_ms == 60

    async def test_values_reach_the_pacer(
        self, tuned_backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        call = _make_mock_incoming_call()
        await tuned_backend._handle_invite(call)
        state = list(tuned_backend._session_states.values())[0]

        pacer = tuned_backend._ensure_pacer(state.session)
        try:
            # codec_rate 8000, mono 16-bit PCM -> 16 bytes per millisecond
            assert pacer._prebuffer_bytes == int(8000 * 1 * 2 * 120 / 1000)
            assert pacer._jitter_headroom == pytest.approx(0.100)
        finally:
            await pacer.stop()


class TestPacketLossConcealment:
    """plc flows into CallSession; concealed_frames syncs into audio stats."""

    def test_default_enabled(self, backend: Any) -> None:
        assert backend._plc is True

    async def test_plc_reaches_call_session(
        self, backend: Any, mock_rtp_bridge: MagicMock
    ) -> None:
        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        assert mock_rtp_bridge.CallSession.call_args.kwargs["plc"] is True

    async def test_plc_disabled_reaches_call_session(
        self, mock_aiosipua: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        with (
            patch("roomkit.voice.backends.sip.import_aiosipua", return_value=mock_aiosipua),
            patch(
                "roomkit.voice.backends.sip.import_rtp_bridge",
                return_value=mock_rtp_bridge,
            ),
        ):
            from roomkit.voice.backends.sip import SIPVoiceBackend

            b = SIPVoiceBackend(
                local_sip_addr=("0.0.0.0", 5060),
                local_rtp_ip="10.0.0.5",
                plc=False,
            )
        call = _make_mock_incoming_call()
        await b._handle_invite(call)

        assert mock_rtp_bridge.CallSession.call_args.kwargs["plc"] is False

    async def test_playout_reaches_call_session(
        self, mock_aiosipua: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        with (
            patch("roomkit.voice.backends.sip.import_aiosipua", return_value=mock_aiosipua),
            patch(
                "roomkit.voice.backends.sip.import_rtp_bridge",
                return_value=mock_rtp_bridge,
            ),
        ):
            from roomkit.voice.backends.sip import SIPVoiceBackend

            b = SIPVoiceBackend(
                local_sip_addr=("0.0.0.0", 5060),
                local_rtp_ip="10.0.0.5",
                playout=True,
                playout_max_delay_ms=300,
            )
        call = _make_mock_incoming_call()
        await b._handle_invite(call)

        kwargs = mock_rtp_bridge.CallSession.call_args.kwargs
        assert kwargs["playout"] is True
        assert kwargs["playout_max_delay_ms"] == 300

    async def test_playout_defaults_off(self, backend: Any, mock_rtp_bridge: MagicMock) -> None:
        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        assert mock_rtp_bridge.CallSession.call_args.kwargs["playout"] is False

    async def test_concealed_frames_synced_at_cleanup(
        self, backend: Any, mock_call_session: MagicMock
    ) -> None:
        call = _make_mock_incoming_call()
        await backend._handle_invite(call)
        state = list(backend._session_states.values())[0]

        mock_call_session.stats = {"concealed_frames": 7}
        backend._cleanup_session(state.session.id)

        assert state.audio_stats.concealed_frames == 7


class TestComfortNoise:
    """cn/cn_payload_type flow into CallSession (RFC 3389)."""

    def test_default_disabled(self, backend: Any) -> None:
        assert backend._cn is False
        assert backend._cn_payload_type == 13

    async def test_cn_defaults_reach_call_session(
        self, backend: Any, mock_rtp_bridge: MagicMock
    ) -> None:
        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        kwargs = mock_rtp_bridge.CallSession.call_args.kwargs
        assert kwargs["cn"] is False
        assert kwargs["cn_payload_type"] == 13

    async def test_cn_enabled_reaches_call_session(
        self, mock_aiosipua: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        with (
            patch("roomkit.voice.backends.sip.import_aiosipua", return_value=mock_aiosipua),
            patch(
                "roomkit.voice.backends.sip.import_rtp_bridge",
                return_value=mock_rtp_bridge,
            ),
        ):
            from roomkit.voice.backends.sip import SIPVoiceBackend

            b = SIPVoiceBackend(
                local_sip_addr=("0.0.0.0", 5060),
                local_rtp_ip="10.0.0.5",
                cn=True,
                cn_payload_type=96,
            )
        call = _make_mock_incoming_call()
        await b._handle_invite(call)

        kwargs = mock_rtp_bridge.CallSession.call_args.kwargs
        assert kwargs["cn"] is True
        assert kwargs["cn_payload_type"] == 96


class TestStart:
    async def test_start_creates_transport_uas_uac(
        self, backend: Any, mock_aiosipua: MagicMock
    ) -> None:
        await backend.start()

        mock_aiosipua.UdpSipTransport.assert_called_once_with(local_addr=("0.0.0.0", 5060))
        mock_aiosipua.SipUAS.assert_called_once()
        mock_aiosipua.SipUAC.assert_called_once()

    async def test_start_registers_callbacks(self, backend: Any, mock_aiosipua: MagicMock) -> None:
        await backend.start()

        uas = mock_aiosipua.SipUAS.return_value
        assert uas.on_invite is not None
        assert uas.on_bye is not None

    async def test_start_calls_uas_start(self, backend: Any, mock_aiosipua: MagicMock) -> None:
        await backend.start()

        uas = mock_aiosipua.SipUAS.return_value
        uas.start.assert_awaited_once()


class TestHandleInvite:
    async def test_invite_creates_session(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        call = _make_mock_incoming_call()

        await backend._handle_invite(call)

        # Session should be created
        assert len(backend._session_states) == 1
        state = list(backend._session_states.values())[0]
        session = state.session
        assert session.state == VoiceSessionState.ACTIVE
        assert session.room_id == "room-42"
        assert session.participant_id == "sess-001"
        assert session.metadata["backend"] == "sip"
        assert session.metadata["call_id"] == "test-call-1"

    async def test_invite_accepts_call(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        call = _make_mock_incoming_call()

        await backend._handle_invite(call)

        call.ringing.assert_called_once()
        call.accept.assert_called_once_with(mock_call_session.sdp_answer)
        mock_call_session.start.assert_awaited_once()

    async def test_invite_no_sdp_rejects(self, backend: Any) -> None:
        call = _make_mock_incoming_call(sdp_offer=None)
        call.sdp_offer = None

        await backend._handle_invite(call)

        call.reject.assert_called_once_with(488, "Not Acceptable Here")
        assert len(backend._session_states) == 0

    async def test_invite_negotiation_failure_rejects(
        self, backend: Any, mock_rtp_bridge: MagicMock
    ) -> None:
        mock_rtp_bridge.CallSession.side_effect = ValueError("No matching codec")
        call = _make_mock_incoming_call()

        await backend._handle_invite(call)

        call.reject.assert_called_once_with(488, "Not Acceptable Here")
        assert len(backend._session_states) == 0

    async def test_invite_wires_audio_callback(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        received: list[tuple[VoiceSession, AudioFrame]] = []
        backend.on_audio_received(lambda s, f: received.append((s, f)))

        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        # Simulate audio from CallSession
        assert mock_call_session.on_audio is not None
        pcm = b"\x00\x01" * 160
        mock_call_session.on_audio(pcm, 0)

        assert len(received) == 1
        sess, frame = received[0]
        assert frame.data == pcm
        assert frame.sample_rate == 8000

    async def test_invite_wires_dtmf_callback(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        received: list[tuple[VoiceSession, DTMFEvent]] = []
        backend.on_dtmf_received(lambda s, e: received.append((s, e)))

        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        # Simulate DTMF from CallSession
        assert mock_call_session.on_dtmf is not None
        mock_call_session.on_dtmf("5", 1280)

        assert len(received) == 1
        sess, event = received[0]
        assert event.digit == "5"
        assert event.duration_ms == 160.0

    async def test_send_dtmf(
        self,
        backend: Any,
        mock_call_session: MagicMock,
        mock_rtp_bridge: MagicMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """The digit is sent, and no log line carries it: it may be a PIN (RFC §17.6)."""
        call = _make_mock_incoming_call()
        await backend._handle_invite(call)
        session = list(backend._session_states.values())[0].session
        caplog.set_level(logging.DEBUG, logger="roomkit")
        backend.send_dtmf(session, "#", 200)
        mock_call_session.rtp_session.send_dtmf.assert_called_once_with("#", 200, timestamp=0)
        backend.send_dtmf(session, "#", 200)
        mock_call_session.rtp_session.send_dtmf.assert_called_with("#", 200, timestamp=2000)
        assert caplog.records
        assert not [r.getMessage() for r in caplog.records if "#" in r.getMessage()]

    async def test_send_dtmf_no_session(self, backend: Any) -> None:
        """send_dtmf with unknown session should warn, not raise."""
        session = VoiceSession(id="unknown", room_id="r", participant_id="p", channel_id="c")
        backend.send_dtmf(session, "1")  # Should not raise

    async def test_invite_fires_on_call_callback(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        calls: list[VoiceSession] = []
        backend.on_call(lambda s: calls.append(s))

        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        assert len(calls) == 1
        assert calls[0].room_id == "room-42"

    async def test_invite_stores_mappings(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        state = list(backend._session_states.values())[0]
        assert state.call_session is mock_call_session
        assert state.incoming_call is call
        assert backend._call_to_session["test-call-1"] == state.session.id
        assert state.send_timestamp == 0
        assert state.codec_rate == 8000
        assert state.clock_rate == 8000


class TestHandleBye:
    async def test_bye_cleans_up_session(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        session = list(backend._session_states.values())[0].session
        assert session.state == VoiceSessionState.ACTIVE

        # Simulate BYE
        backend._handle_bye(call, MagicMock())

        # Allow async task (close) to run
        await asyncio.sleep(0.01)

        assert session.state == VoiceSessionState.ENDED
        assert len(backend._session_states) == 0
        assert len(backend._call_to_session) == 0

    async def test_bye_fires_disconnect_callback(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        disconnected: list[VoiceSession] = []
        backend.on_call_disconnected(lambda s: disconnected.append(s))

        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        backend._handle_bye(call, MagicMock())
        await asyncio.sleep(0.01)

        assert len(disconnected) == 1
        assert disconnected[0].state == VoiceSessionState.ENDED

    async def test_bye_fires_all_disconnect_callbacks(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        fired1: list[VoiceSession] = []
        fired2: list[VoiceSession] = []
        backend.on_call_disconnected(lambda s: fired1.append(s))
        backend.on_client_disconnected(lambda s: fired2.append(s))

        call = _make_mock_incoming_call()
        await backend._handle_invite(call)
        backend._handle_bye(call, MagicMock())
        await asyncio.sleep(0.01)

        assert len(fired1) == 1
        assert len(fired2) == 1
        assert fired1[0].id == fired2[0].id

    async def test_bye_unknown_call_id(self, backend: Any) -> None:
        call = _make_mock_incoming_call(call_id="unknown")

        # Should not raise
        backend._handle_bye(call, MagicMock())


class TestConnect:
    async def test_connect_returns_existing_session(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        session_id = list(backend._session_states.keys())[0]
        result = await backend.connect(
            "room-42", "user-1", "voice-1", metadata={"session_id": session_id}
        )
        assert result.id == session_id
        assert result.room_id == "room-42"
        assert result.channel_id == "voice-1"

    async def test_connect_no_session_id_raises(self, backend: Any) -> None:
        with pytest.raises(ValueError, match="session_id"):
            await backend.connect("room-1", "user-1", "voice-1")

    async def test_connect_unknown_session_id_raises(self, backend: Any) -> None:
        with pytest.raises(ValueError, match="session_id"):
            await backend.connect(
                "room-1", "user-1", "voice-1", metadata={"session_id": "nonexistent"}
            )


class TestDisconnect:
    async def test_disconnect_sends_bye_and_closes(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        call = _make_mock_incoming_call()
        # Set dialog state so disconnect() tries to send BYE
        call.dialog.state = "confirmed"
        await backend._handle_invite(call)

        session = list(backend._session_states.values())[0].session
        await backend.disconnect(session)

        mock_call_session.close.assert_awaited_once()
        assert session.state == VoiceSessionState.ENDED
        assert len(backend._session_states) == 0

    async def test_disconnect_cleans_state(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        session = list(backend._session_states.values())[0].session
        await backend.disconnect(session)

        assert backend.get_session(session.id) is None
        assert session.id not in backend._session_states


class TestSendAudio:
    async def test_send_audio_bytes(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        session = list(backend._session_states.values())[0].session

        # 20ms frame at 8kHz = 160 samples = 320 bytes
        pcm = b"\x00\x01" * 160
        await backend.send_audio(session, pcm)
        backend.end_of_response(session)
        await asyncio.wait_for(backend.wait_playback(session), 2)  # paced, through its EOR

        mock_call_session.send_audio_pcm.assert_called_once_with(pcm, 0)

    async def test_send_audio_bytes_multiple_frames(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        session = list(backend._session_states.values())[0].session

        # Two 20ms frames = 640 bytes
        pcm = b"\x00\x01" * 320
        await backend.send_audio(session, pcm)
        backend.end_of_response(session)
        await asyncio.wait_for(backend.wait_playback(session), 2)  # paced, through its EOR

        calls = mock_call_session.send_audio_pcm.call_args_list
        assert len(calls) == 2
        assert calls[0].args == (pcm[:320], 0)
        assert calls[1].args == (pcm[320:], 160)

    async def test_send_audio_stream(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        session = list(backend._session_states.values())[0].session

        pcm = b"\x00\x01" * 160
        await backend.send_audio(session, _chunks_from_bytes(pcm))

        mock_call_session.send_audio_pcm.assert_called_once_with(pcm, 0)

    async def test_send_audio_no_session(self, backend: Any) -> None:
        session = VoiceSession(
            id="nonexistent",
            room_id="room-1",
            participant_id="user-1",
            channel_id="voice-1",
        )
        # Should not raise
        await backend.send_audio(session, b"\x00\x01" * 160)


class TestCancelAudio:
    async def test_cancel_not_playing(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        session = list(backend._session_states.values())[0].session
        assert await backend.cancel_audio(session) is False

    async def test_is_playing(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        session = list(backend._session_states.values())[0].session
        assert backend.is_playing(session) is False


class TestPortAllocation:
    def test_unique_port_allocation(self, backend: Any) -> None:
        p1 = backend._allocate_rtp_port()
        p2 = backend._allocate_rtp_port()
        p3 = backend._allocate_rtp_port()

        # Ports must be unique even-numbered values in the configured range
        assert len({p1, p2, p3}) == 3
        for p in (p1, p2, p3):
            assert 10000 <= p < 20000
            assert p % 2 == 0

    def test_exhaustion_raises(self, backend: Any) -> None:
        # Exhaust all available ports
        allocated = []
        while backend._available_ports:
            allocated.append(backend._allocate_rtp_port())
        import pytest

        with pytest.raises(RuntimeError, match="No RTP ports available"):
            backend._allocate_rtp_port()

    def test_release_allows_reuse(self, backend: Any) -> None:
        p1 = backend._allocate_rtp_port()
        backend._release_rtp_port(p1)
        # After release, the port should be available again
        assert p1 in backend._available_ports
        assert p1 not in backend._allocated_ports


class TestSessionQueries:
    async def test_get_session(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        session = list(backend._session_states.values())[0].session
        assert backend.get_session(session.id) is session
        assert backend.get_session("nonexistent") is None

    async def test_list_sessions(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        sessions = backend.list_sessions("room-42")
        assert len(sessions) == 1

        sessions = backend.list_sessions("other-room")
        assert len(sessions) == 0


class TestClose:
    async def test_close_disconnects_all(
        self,
        backend: Any,
        mock_call_session: MagicMock,
        mock_rtp_bridge: MagicMock,
        mock_aiosipua: MagicMock,
    ) -> None:
        await backend.start()

        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        session = list(backend._session_states.values())[0].session
        await backend.close()

        assert session.state == VoiceSessionState.ENDED
        assert len(backend._session_states) == 0

        uas = mock_aiosipua.SipUAS.return_value
        uas.stop.assert_awaited_once()


class TestXHeaderRouting:
    async def test_room_id_from_x_header(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        call = _make_mock_incoming_call(room_id="custom-room")
        await backend._handle_invite(call)

        session = list(backend._session_states.values())[0].session
        assert session.room_id == "custom-room"

    async def test_room_id_fallback_to_call_id(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        call = _make_mock_incoming_call(room_id=None, call_id="fallback-call")
        await backend._handle_invite(call)

        session = list(backend._session_states.values())[0].session
        assert session.room_id == "fallback-call"

    async def test_participant_id_from_session_header(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        call = _make_mock_incoming_call(session_id="participant-99")
        await backend._handle_invite(call)

        session = list(backend._session_states.values())[0].session
        assert session.participant_id == "participant-99"

    async def test_participant_id_fallback_to_caller(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        call = _make_mock_incoming_call(session_id=None, caller="sip:alice@example.com")
        await backend._handle_invite(call)

        session = list(backend._session_states.values())[0].session
        assert session.participant_id == "sip:alice@example.com"

    async def test_x_headers_stored_in_metadata(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        call = _make_mock_incoming_call(
            x_headers={"X-Room-ID": "r1", "X-Tenant": "t1", "X-Language": "fr"}
        )
        await backend._handle_invite(call)

        session = list(backend._session_states.values())[0].session
        assert session.metadata["x_headers"]["X-Language"] == "fr"


class TestCallbackRegistrations:
    def test_on_audio_received(self, backend: Any) -> None:
        cb = MagicMock()
        backend.on_audio_received(cb)
        assert backend._audio_received_callback is cb

    def test_on_barge_in(self, backend: Any) -> None:
        cb = MagicMock()
        backend.on_barge_in(cb)
        assert cb in backend._barge_in_callbacks

    def test_on_dtmf_received(self, backend: Any) -> None:
        cb = MagicMock()
        backend.on_dtmf_received(cb)
        assert cb in backend._dtmf_callbacks

    def test_on_call(self, backend: Any) -> None:
        cb = MagicMock()
        backend.on_call(cb)
        assert backend._on_call_callback is cb

    def test_on_call_disconnected(self, backend: Any) -> None:
        cb = MagicMock()
        backend.on_call_disconnected(cb)
        assert cb in backend._disconnect_callbacks

    def test_on_client_disconnected_appends(self, backend: Any) -> None:
        cb1 = MagicMock()
        cb2 = MagicMock()
        backend.on_client_disconnected(cb1)
        backend.on_client_disconnected(cb2)
        assert len(backend._disconnect_callbacks) == 2


class TestMultipleCalls:
    async def test_two_concurrent_calls(self, backend: Any, mock_rtp_bridge: MagicMock) -> None:
        session1 = _make_mock_call_session()
        session2 = _make_mock_call_session()
        mock_rtp_bridge.CallSession.side_effect = [session1, session2]

        call1 = _make_mock_incoming_call(call_id="call-1", room_id="room-a", session_id="s1")
        call2 = _make_mock_incoming_call(call_id="call-2", room_id="room-b", session_id="s2")

        await backend._handle_invite(call1)
        await backend._handle_invite(call2)

        assert len(backend._session_states) == 2
        rooms = {st.session.room_id for st in backend._session_states.values()}
        assert rooms == {"room-a", "room-b"}

        assert backend.list_sessions("room-a") != []
        assert backend.list_sessions("room-b") != []


class TestSessionIdFixation:
    """``X-Session-ID`` is caller-chosen, so a second INVITE must not seize it.

    Everything downstream — send_audio, send_dtmf, disconnect, and the voice
    channel's room binding — is keyed on the session id alone.
    """

    async def test_second_invite_on_a_live_session_id_is_refused(
        self, backend: Any, mock_rtp_bridge: MagicMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The second INVITE is refused; its WARNING names the session and
        the call, and its caller's address, which can be a number, reaches
        no record above DEBUG (RMK-2589)."""
        victim = _make_mock_incoming_call(call_id="call-1", session_id="caller-123")
        attacker = _make_mock_incoming_call(
            call_id="call-2", session_id="caller-123", caller="sip:+15145550123@pbx.example"
        )

        await backend._handle_invite(victim)
        assert "caller-123" in backend._session_states
        established = backend._session_states["caller-123"]

        with caplog.at_level(logging.DEBUG, logger="roomkit"):
            await backend._handle_invite(attacker)

        attacker.reject.assert_called_once()
        assert attacker.reject.call_args[0][0] == 486
        attacker.accept.assert_not_called()
        # The established session is untouched, not displaced.
        assert backend._session_states["caller-123"] is established
        above_debug = [r.getMessage() for r in caplog.records if r.levelno > logging.DEBUG]
        assert above_debug == [
            "Rejecting INVITE: session id caller-123 is already in use (call_id=call-2)"
        ]

    async def test_refused_invite_leaks_no_rtp_port(
        self, backend: Any, mock_rtp_bridge: MagicMock
    ) -> None:
        victim = _make_mock_incoming_call(call_id="call-1", session_id="caller-123")
        await backend._handle_invite(victim)
        allocated_after_first = set(backend._allocated_ports)

        for i in range(5):
            dup = _make_mock_incoming_call(call_id=f"dup-{i}", session_id="caller-123")
            await backend._handle_invite(dup)

        assert backend._allocated_ports == allocated_after_first

    async def test_refused_invite_does_not_pollute_call_mapping(
        self, backend: Any, mock_rtp_bridge: MagicMock
    ) -> None:
        victim = _make_mock_incoming_call(call_id="call-1", session_id="caller-123")
        await backend._handle_invite(victim)

        attacker = _make_mock_incoming_call(call_id="call-2", session_id="caller-123")
        await backend._handle_invite(attacker)

        # A BYE on the attacker's Call-ID must not resolve to the victim.
        assert "call-2" not in backend._call_to_session
        assert backend._call_to_session["call-1"] == "caller-123"

    async def test_id_is_reusable_once_the_session_ends(
        self, backend: Any, mock_rtp_bridge: MagicMock
    ) -> None:
        """Refusal is about live ids — a finished call frees its id."""
        first = _make_mock_incoming_call(call_id="call-1", session_id="caller-123")
        await backend._handle_invite(first)
        backend._cleanup_session("caller-123")

        second = _make_mock_incoming_call(call_id="call-2", session_id="caller-123")
        await backend._handle_invite(second)

        second.reject.assert_not_called()
        assert "caller-123" in backend._session_states

    async def test_concurrent_invites_on_one_id_admit_only_one(
        self, backend: Any, mock_rtp_bridge: MagicMock
    ) -> None:
        """The reservation has to survive the awaits during setup."""
        call1 = _make_mock_incoming_call(call_id="call-1", session_id="caller-123")
        call2 = _make_mock_incoming_call(call_id="call-2", session_id="caller-123")

        await asyncio.gather(backend._handle_invite(call1), backend._handle_invite(call2))

        assert len(backend._session_states) == 1
        rejects = [c.reject.called for c in (call1, call2)]
        assert rejects.count(True) == 1

    async def test_distinct_ids_are_unaffected(
        self, backend: Any, mock_rtp_bridge: MagicMock
    ) -> None:
        mock_rtp_bridge.CallSession.side_effect = [
            _make_mock_call_session(),
            _make_mock_call_session(),
        ]
        call1 = _make_mock_incoming_call(call_id="call-1", session_id="s1")
        call2 = _make_mock_incoming_call(call_id="call-2", session_id="s2")

        await backend._handle_invite(call1)
        await backend._handle_invite(call2)

        assert set(backend._session_states) == {"s1", "s2"}
        call1.reject.assert_not_called()
        call2.reject.assert_not_called()


class TestSessionCap:
    """An unbounded session count is an unbounded RTP port pool drain."""

    async def test_invite_past_the_cap_is_refused_with_503(
        self, backend: Any, mock_rtp_bridge: MagicMock
    ) -> None:
        backend._max_sessions = 2
        mock_rtp_bridge.CallSession.side_effect = [_make_mock_call_session() for _ in range(4)]

        for i in range(2):
            call = _make_mock_incoming_call(call_id=f"call-{i}", session_id=f"s{i}")
            await backend._handle_invite(call)
        assert len(backend._session_states) == 2

        overflow = _make_mock_incoming_call(call_id="call-x", session_id="sx")
        await backend._handle_invite(overflow)

        overflow.reject.assert_called_once()
        assert overflow.reject.call_args[0][0] == 503
        assert len(backend._session_states) == 2
        assert "sx" not in backend._session_states

    async def test_cap_frees_up_when_a_call_ends(
        self, backend: Any, mock_rtp_bridge: MagicMock
    ) -> None:
        backend._max_sessions = 1
        mock_rtp_bridge.CallSession.side_effect = [_make_mock_call_session() for _ in range(3)]

        first = _make_mock_incoming_call(call_id="call-1", session_id="s1")
        await backend._handle_invite(first)
        backend._cleanup_session("s1")

        second = _make_mock_incoming_call(call_id="call-2", session_id="s2")
        await backend._handle_invite(second)

        second.reject.assert_not_called()
        assert "s2" in backend._session_states

    async def test_zero_means_no_limit(self, backend: Any, mock_rtp_bridge: MagicMock) -> None:
        backend._max_sessions = 0
        mock_rtp_bridge.CallSession.side_effect = [_make_mock_call_session() for _ in range(5)]

        for i in range(5):
            call = _make_mock_incoming_call(call_id=f"call-{i}", session_id=f"s{i}")
            await backend._handle_invite(call)

        assert len(backend._session_states) == 5


class TestSessionExpiry:
    """A call that never sends RTP must not hold its port forever."""

    @staticmethod
    def _state(*, created_at: float, inbound_packets: int, last_ts: float) -> Any:
        state = SIPSessionState(session=MagicMock(), created_at=created_at)
        state.audio_stats.inbound_packets = inbound_packets
        state.audio_stats.inbound_last_ts = last_ts
        return state

    def test_answered_but_silent_session_expires(self, backend: Any) -> None:
        backend._rtp_establishment_timeout = 60.0
        now = 1000.0
        st = self._state(created_at=now - 61.0, inbound_packets=0, last_ts=0.0)

        reason = backend._expiry_reason("sess-1", st, now)

        assert reason is not None
        assert "never established" in reason

    def test_answered_but_silent_session_is_given_its_grace(self, backend: Any) -> None:
        backend._rtp_establishment_timeout = 60.0
        now = 1000.0
        st = self._state(created_at=now - 10.0, inbound_packets=0, last_ts=0.0)

        assert backend._expiry_reason("sess-1", st, now) is None

    def test_a_talking_session_is_kept(self, backend: Any) -> None:
        backend._rtp_inactivity_timeout = 30.0
        backend._rtp_establishment_timeout = 60.0
        now = 1000.0
        # Long-lived, so past the establishment threshold, but still speaking.
        st = self._state(created_at=now - 3600.0, inbound_packets=500, last_ts=now - 1.0)

        assert backend._expiry_reason("sess-1", st, now) is None

    def test_a_session_that_fell_silent_expires_on_inactivity(self, backend: Any) -> None:
        backend._rtp_inactivity_timeout = 30.0
        now = 1000.0
        st = self._state(created_at=now - 3600.0, inbound_packets=500, last_ts=now - 31.0)

        reason = backend._expiry_reason("sess-1", st, now)

        assert reason is not None
        assert "inactivity" in reason

    def test_establishment_timeout_can_be_disabled(self, backend: Any) -> None:
        backend._rtp_establishment_timeout = 0.0
        now = 1000.0
        st = self._state(created_at=now - 100_000.0, inbound_packets=0, last_ts=0.0)

        assert backend._expiry_reason("sess-1", st, now) is None


class TestRtpAddressValidation:
    """The SDP ``c=`` line steers outbound media, and nothing downstream rechecks it."""

    @pytest.mark.parametrize(
        "addr",
        [
            ("10.0.0.1", 20000),
            ("203.0.113.9", 5004),
            ("sip.example.com", 20000),
        ],
    )
    def test_usable_addresses_accepted(self, addr: Any) -> None:
        assert is_usable_rtp_address(addr) is True

    @pytest.mark.parametrize(
        "addr",
        [
            None,
            ("0.0.0.0", 20000),  # RFC 3264 hold, not a destination
            ("::", 20000),
            ("127.0.0.1", 20000),  # would aim the stream at ourselves
            ("224.0.0.1", 20000),  # multicast is never a unicast leg
            ("169.254.1.1", 20000),
            ("10.0.0.1", 0),  # port 0 disables the media line
            ("10.0.0.1", 70000),
        ],
    )
    def test_unusable_addresses_rejected(self, addr: Any) -> None:
        assert is_usable_rtp_address(addr) is False

    async def test_reinvite_cannot_redirect_media_to_an_unusable_address(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        call = _make_mock_incoming_call()
        await backend._handle_invite(call)
        original = mock_call_session.remote_addr

        reinvite = _make_mock_incoming_call()
        reinvite.sdp_offer.rtp_address = ("127.0.0.1", 31337)
        backend._handle_reinvite(reinvite)

        mock_call_session.update_remote.assert_not_called()
        assert mock_call_session.remote_addr == original

    async def test_reinvite_still_follows_a_legitimate_move(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        reinvite = _make_mock_incoming_call()
        reinvite.sdp_offer.rtp_address = ("10.0.0.9", 20002)
        backend._handle_reinvite(reinvite)

        mock_call_session.update_remote.assert_called_once_with(("10.0.0.9", 20002))


class TestOutOfDialogInviteReusingACallId:
    """A known Call-ID must not be a shortcut past authentication."""

    async def test_inbound_call_id_reuse_is_not_treated_as_a_reinvite(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        victim = _make_mock_incoming_call(call_id="call-1", session_id="sess-1")
        await backend._handle_invite(victim)
        original = mock_call_session.remote_addr

        # Same Call-ID, arriving at _handle_invite rather than on_reinvite —
        # so the UAS did not recognise it as in-dialog.
        forged = _make_mock_incoming_call(call_id="call-1", session_id="sess-1")
        forged.sdp_offer.rtp_address = ("203.0.113.66", 40404)
        await backend._handle_invite(forged)

        mock_call_session.update_remote.assert_not_called()
        assert mock_call_session.remote_addr == original
        forged.reject.assert_called_once()
        assert forged.reject.call_args[0][0] == 486

    async def test_outbound_reinvite_shortcut_still_works(
        self, backend: Any, mock_call_session: MagicMock
    ) -> None:
        """The case the shortcut exists for must keep working."""
        session_id = "outbound-1"
        state = SIPSessionState(session=MagicMock(), call_session=mock_call_session)
        state.outgoing_call = MagicMock()
        backend._session_states[session_id] = state
        backend._call_to_session["call-out"] = session_id

        reinvite = _make_mock_incoming_call(call_id="call-out")
        reinvite.sdp_offer.rtp_address = ("10.0.0.9", 20002)
        await backend._handle_invite(reinvite)

        mock_call_session.update_remote.assert_called_once_with(("10.0.0.9", 20002))
        reinvite.reject.assert_not_called()


class TestHandleReInvite:
    async def test_reinvite_with_active_session_accepts(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        """re-INVITE on an established call is accepted with the existing SDP answer."""
        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        reinvite_call = _make_mock_incoming_call(call_id="test-call-1")
        backend._handle_reinvite(reinvite_call)

        reinvite_call.accept.assert_called_once_with(mock_call_session.sdp_answer)

    async def test_reinvite_updates_rtp_address(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        """re-INVITE with a new RTP address should call update_remote."""
        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        new_sdp = MagicMock()
        new_sdp.rtp_address = ("10.0.0.2", 30000)
        reinvite_call = _make_mock_incoming_call(call_id="test-call-1", sdp_offer=new_sdp)
        backend._handle_reinvite(reinvite_call)

        mock_call_session.update_remote.assert_called_once_with(("10.0.0.2", 30000))

    async def test_reinvite_before_call_session_accepted_deferred(
        self, backend: Any, mock_call_session: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        """re-INVITE arriving before _session_states is populated (dial() race) must be
        deferred: accept() is NOT called immediately, but IS called after CallSession is ready.

        Simulates the window between _call_to_session being set (line 659 in dial()) and
        _session_states being populated (line 710), which spans the async await on
        call_session.start().
        """
        session_id = "outbound-call-1"

        # Step 1: Simulate early _call_to_session mapping (as dial() does at line 659)
        # but do NOT yet create _session_states — this is the race window.
        backend._call_to_session[session_id] = session_id

        # Step 2: re-INVITE arrives during the race window
        reinvite_call = _make_mock_incoming_call(call_id=session_id)
        backend._handle_reinvite(reinvite_call)

        # The call must NOT be accepted yet (no CallSession available)
        reinvite_call.accept.assert_not_called()
        # The call must be stored for deferred acceptance
        assert backend._pending_reinvite_calls.get(session_id) is reinvite_call

        # Step 3: Simulate dial() completing — create the session state and apply deferral
        from roomkit.voice.backends._sip_types import SIPSessionState as _SIPSessionState
        from roomkit.voice.base import VoiceSession, VoiceSessionState

        session = VoiceSession(
            id=session_id,
            room_id="room-dial",
            participant_id="sip:dest@example.com",
            channel_id="voice",
            state=VoiceSessionState.ACTIVE,
            metadata={"backend": "sip"},
        )
        state = _SIPSessionState(
            session=session,
            call_session=mock_call_session,
        )
        backend._session_states[session_id] = state
        backend._call_to_session[session_id] = session_id

        # Consume the pending call as dial() does after state creation
        pending_call = (
            backend._pending_reinvite_calls.pop(session_id, None) or state.pending_reinvite_call
        )
        state.pending_reinvite_call = None
        if pending_call is not None:
            pending_call.accept(mock_call_session.sdp_answer)

        # Now accept() must have been called with the SDP answer
        reinvite_call.accept.assert_called_once_with(mock_call_session.sdp_answer)
        # The pending dict must be cleared
        assert session_id not in backend._pending_reinvite_calls


# ---------------------------------------------------------------------------
# Fix #1: call_session.start() failure in inbound path
# ---------------------------------------------------------------------------


class TestHandleInviteStartFailure:
    """Verify cleanup when call_session.start() raises after call.accept()."""

    async def test_start_failure_releases_port(
        self, backend: Any, mock_call_session: MagicMock
    ) -> None:
        mock_call_session.start.side_effect = RuntimeError("bind failed")
        initial_ports = len(backend._available_ports)

        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        # Port returned to pool, no session created
        assert len(backend._available_ports) == initial_ports
        assert len(backend._session_states) == 0

    async def test_start_failure_closes_call_session(
        self, backend: Any, mock_call_session: MagicMock
    ) -> None:
        mock_call_session.start.side_effect = RuntimeError("bind failed")

        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        mock_call_session.close.assert_awaited_once()

    async def test_start_failure_does_not_fire_callbacks(
        self, backend: Any, mock_call_session: MagicMock
    ) -> None:
        mock_call_session.start.side_effect = RuntimeError("bind failed")
        calls_received: list[Any] = []
        backend.on_call(lambda s: calls_received.append(s))

        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        assert len(calls_received) == 0

    async def test_start_failure_sends_bye(
        self, backend: Any, mock_call_session: MagicMock
    ) -> None:
        mock_call_session.start.side_effect = RuntimeError("bind failed")
        backend._uac = MagicMock()

        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        backend._uac.send_bye.assert_called_once()


# ---------------------------------------------------------------------------
# Fix #2: _handle_bye awaits close before cleanup
# ---------------------------------------------------------------------------


class TestHandleByeOrdering:
    """Verify that call_session.close() completes before port release."""

    async def test_bye_closes_before_cleanup(
        self, backend: Any, mock_call_session: MagicMock
    ) -> None:
        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        order: list[str] = []
        original_close = mock_call_session.close

        async def tracked_close() -> None:
            order.append("close")
            await original_close()

        mock_call_session.close = tracked_close

        original_cleanup = backend._cleanup_session

        def tracked_cleanup(sid: str) -> None:
            order.append("cleanup")
            original_cleanup(sid)

        backend._cleanup_session = tracked_cleanup

        backend._handle_bye(call, MagicMock())
        async with asyncio.timeout(2):  # the BYE is handled in a task of its own
            while len(order) < 2:
                await asyncio.sleep(0.005)

        assert order == ["close", "cleanup"]

    async def test_bye_fires_disconnect_after_close(
        self, backend: Any, mock_call_session: MagicMock
    ) -> None:
        call = _make_mock_incoming_call()
        await backend._handle_invite(call)

        order: list[str] = []
        original_close = mock_call_session.close

        async def tracked_close() -> None:
            order.append("close")
            await original_close()

        mock_call_session.close = tracked_close

        def disconnect_cb(session: Any) -> None:
            order.append("disconnect_cb")

        backend.on_call_disconnected(disconnect_cb)

        backend._handle_bye(call, MagicMock())
        async with asyncio.timeout(2):  # the BYE is handled in a task of its own
            while len(order) < 2:
                await asyncio.sleep(0.005)

        assert order == ["close", "disconnect_cb"]


class TestAckTimeout:
    """Answering and never acknowledging is the cheapest way to leak a session.

    The dialog looks established to us, so no BYE arrives; and no RTP was ever
    sent, so the inactivity watchdog has nothing to measure against. aiosipua
    gives up after 64×T1 and drops its own state — this is how ours goes too.
    """

    async def test_the_session_is_released(self, backend: Any, mock_rtp_bridge: MagicMock) -> None:
        call = _make_mock_incoming_call(call_id="call-1", session_id="s1")
        await backend._handle_invite(call)
        assert "s1" in backend._session_states

        backend._handle_ack_timeout(call)
        await asyncio.sleep(0)
        await asyncio.sleep(0)

        assert "s1" not in backend._session_states
        assert "call-1" not in backend._call_to_session

    async def test_the_rtp_port_goes_back_to_the_pool(
        self, backend: Any, mock_rtp_bridge: MagicMock
    ) -> None:
        before = set(backend._allocated_ports)
        call = _make_mock_incoming_call(call_id="call-1", session_id="s1")
        await backend._handle_invite(call)
        assert backend._allocated_ports != before

        backend._handle_ack_timeout(call)
        await asyncio.sleep(0)
        await asyncio.sleep(0)

        assert backend._allocated_ports == before

    async def test_the_application_is_told(self, backend: Any, mock_rtp_bridge: MagicMock) -> None:
        disconnected: list[Any] = []
        backend.on_client_disconnected(lambda s: disconnected.append(s))

        call = _make_mock_incoming_call(call_id="call-1", session_id="s1")
        await backend._handle_invite(call)
        backend._handle_ack_timeout(call)
        await asyncio.sleep(0)
        await asyncio.sleep(0)

        assert len(disconnected) == 1

    async def test_an_unknown_call_id_is_a_no_op(self, backend: Any) -> None:
        stranger = _make_mock_incoming_call(call_id="never-seen")
        backend._handle_ack_timeout(stranger)
        assert backend._session_states == {}

    async def test_the_handler_is_wired_to_the_uas(
        self, backend: Any, mock_aiosipua: MagicMock
    ) -> None:
        """A handler nothing calls is the bug this fixes."""
        await backend.start()
        assert backend._uas.on_ack_timeout == backend._handle_ack_timeout
        await backend.close()


class TestSymmetricRtp:
    """Latching is reachable from roomkit, and off unless asked for.

    aiosipua 0.7.1 forwards the parameter to aiortp; before that release it
    was dropped in the bridge, so the option existed in aiortp and could not
    be turned on from here at all.
    """

    def test_it_is_off_by_default(self, backend: Any) -> None:
        assert backend._symmetric_rtp is False

    async def test_the_default_reaches_the_bridge(
        self, backend: Any, mock_rtp_bridge: MagicMock
    ) -> None:
        await backend._handle_invite(_make_mock_incoming_call())
        assert mock_rtp_bridge.CallSession.call_args.kwargs["symmetric_rtp"] is False

    async def test_enabling_it_reaches_the_bridge(
        self, mock_aiosipua: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        with (
            patch("roomkit.voice.backends.sip.import_aiosipua", return_value=mock_aiosipua),
            patch("roomkit.voice.backends.sip.import_rtp_bridge", return_value=mock_rtp_bridge),
        ):
            from roomkit.voice.backends.sip import SIPVoiceBackend

            backend = SIPVoiceBackend(
                local_sip_addr=("0.0.0.0", 5060),
                local_rtp_ip="10.0.0.5",
                rtp_port_start=10000,
                rtp_port_end=20000,
                symmetric_rtp=True,
            )

        await backend._handle_invite(_make_mock_incoming_call())
        assert mock_rtp_bridge.CallSession.call_args.kwargs["symmetric_rtp"] is True

    async def test_the_outbound_path_carries_it_too(
        self, mock_aiosipua: MagicMock, mock_rtp_bridge: MagicMock
    ) -> None:
        """dial() builds its own CallSession — an easy site to miss."""
        import inspect

        from roomkit.voice.backends import sip_calling

        src = inspect.getsource(sip_calling.SIPCallingMixin.dial)
        assert "symmetric_rtp=self._symmetric_rtp" in src


class TestBlindTransfer:
    async def test_missing_notify_never_confirms_or_repeats(self, backend: Any) -> None:
        from roomkit.voice.backends._sip_types import SIPSessionState

        await backend.start()
        session = VoiceSession(id="leg", room_id="room", participant_id="p", channel_id="c")
        target = "sip:desk@localhost"
        with pytest.raises(RuntimeError):
            await backend.blind_transfer(session, target)
        backend._session_states["leg"] = SIPSessionState(
            session=session, outgoing_call=MagicMock()
        )
        backend._call_to_session["leg"] = "leg"
        assert await backend.blind_transfer(session, target, timeout=0.01) is None
        backend._uas.on_transfer_progress("leg", 200, "Late")
        with pytest.raises(RuntimeError):
            await backend.blind_transfer(session, target)
        backend._uac.send_refer.assert_called_once()
        backend._cleanup_session("leg")
        await backend.close()

    @pytest.mark.parametrize("code", [200, 486, None])
    async def test_confirmed_or_disconnected(self, backend: Any, code: int | None) -> None:
        from roomkit.voice.backends._sip_types import SIPSessionState

        await backend.start()
        session = VoiceSession(id="leg", room_id="room", participant_id="p", channel_id="c")
        call = MagicMock(call_id="leg")
        backend._session_states["leg"] = SIPSessionState(session=session, outgoing_call=call)
        backend._call_to_session["leg"] = "leg"
        target = "sip:desk@localhost"
        with pytest.raises(ValueError):
            await backend.blind_transfer(session, target + "\r\nX: foo")
        task = asyncio.create_task(backend.blind_transfer(session, target))
        await asyncio.sleep(0)
        backend._uac.send_refer.assert_called_once_with(call.dialog, target, call.remote_addr)
        backend._uas.on_transfer_progress("unrelated", 200, "OK")
        backend._uas.on_transfer_progress("leg", 100, "Trying")
        assert not task.done()
        with pytest.raises(RuntimeError):
            await backend.blind_transfer(session, target)
        if code is not None:
            backend._uas.on_transfer_progress("leg", code, "Final")
        backend._cleanup_session("leg")
        assert await asyncio.wait_for(task, 1) == code
        await backend.close()
