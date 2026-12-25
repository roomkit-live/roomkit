"""A fake carrier for audio/video channel lifecycle tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from unittest.mock import AsyncMock, MagicMock

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_sdp_offer(*, has_video: bool = True) -> MagicMock:
    """Build a mock SDP offer with audio and optionally video."""
    audio_media = MagicMock(media="audio")
    video_media = MagicMock(media="video") if has_video else None

    offer = MagicMock()
    offer.audio = audio_media
    offer.video = video_media
    offer.rtp_address = ("10.0.0.1", 20000)
    offer.video_rtp_address = ("10.0.0.1", 20002) if has_video else None
    offer.media = [audio_media] + ([video_media] if video_media else [])
    return offer


def _mock_aiosipua() -> MagicMock:
    """Build a mock aiosipua module with transport, UAS, UAC."""
    mock = MagicMock()
    mock.UdpSipTransport.return_value = MagicMock()
    mock.SipUAS.return_value = MagicMock(start=AsyncMock())
    mock.SipUAC.return_value = MagicMock()
    return mock


def _mock_rtp_bridge(av_offer) -> MagicMock:
    """Build a mock rtp_bridge module with CallSession."""
    mock = MagicMock()

    # Audio CallSession
    audio_cs = MagicMock()
    audio_cs.sdp_answer = MagicMock()
    audio_cs.sdp_answer.media = [MagicMock(media="audio")]
    audio_cs.sdp_answer.version = 0
    audio_cs.sdp_answer.origin = MagicMock(address="10.0.0.5")
    audio_cs.sdp_answer.session_name = "-"
    audio_cs.sdp_answer.connection = MagicMock(address="10.0.0.5")
    audio_cs.sdp_answer.bandwidths = []
    audio_cs.sdp_answer.timing = MagicMock()
    audio_cs.sdp_answer.attributes = {}
    audio_cs.codec_sample_rate = 8000
    audio_cs.clock_rate = 8000
    audio_cs.remote_addr = ("10.0.0.1", 20000)
    audio_cs.start = AsyncMock()
    audio_cs.close = AsyncMock()
    mock.CallSession.return_value = audio_cs

    return mock


def _mock_video_bridge() -> MagicMock:
    """Build a mock video_bridge module with VideoCallSession."""
    mock = MagicMock()

    video_cs = MagicMock()
    video_media = MagicMock(media="video")
    video_cs.sdp_answer = MagicMock()
    video_cs.sdp_answer.video = video_media
    video_cs.remote_addr = ("10.0.0.1", 20002)
    video_cs.start = AsyncMock()
    video_cs.close = AsyncMock()
    mock.VideoCallSession.return_value = video_cs

    return mock


@dataclass
class _FakeCall:
    """Minimal fake IncomingCall for testing."""

    call_id: str = "test-call-1"
    sdp_offer: MagicMock | None = None
    caller: str = "sip:alice@example.com"
    callee: str = "sip:bot@example.com"
    room_id: str | None = "room-1"
    session_id: str | None = "session-1"
    x_headers: dict[str, str] = field(default_factory=dict)
    source_addr: tuple[str, int] = ("10.0.0.1", 5060)
    invite: MagicMock = field(default_factory=lambda: MagicMock(from_addr=None))
    dialog: MagicMock = field(default_factory=MagicMock)

    def ringing(self) -> None:
        pass

    def accept(self, sdp_answer: object) -> None:
        self._accepted_sdp = sdp_answer

    def reject(self, code: int, reason: str) -> None:
        self._rejected = (code, reason)
