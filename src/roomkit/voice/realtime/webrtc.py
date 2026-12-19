"""Direct WebRTC signaling for a caller-owned peer (RFC §12.4.3)."""

from __future__ import annotations

from dataclasses import dataclass, field

_DIRECTIONS = {"sendonly", "recvonly", "sendrecv", "inactive"}


def _media(sdp: str, video: bool, *, answer: bool) -> tuple[str, ...]:
    """Check the media contract. ICE, DTLS and SDP syntax belong to the peers."""
    if not isinstance(sdp, str) or len(sdp.encode()) > 65536 or "\x00" in sdp:
        raise ValueError("Invalid WebRTC description")
    lines = sdp.replace("\r\n", "\n").split("\n")
    if lines[0] != "v=0" or any("\r" in line or line != line.lstrip() for line in lines):
        raise ValueError("Invalid WebRTC description")
    expected = {"audio": "sendrecv", "application": "sendrecv"}
    if video:
        expected["video"] = "recvonly" if answer else "sendonly"
    directions: dict[str, str] = {}
    disabled: set[str] = set()
    section = ""
    for line in lines:
        if line.startswith("m="):
            parts = line[2:].split()
            if len(parts) < 4 or parts[0] not in expected or parts[0] in directions:
                raise ValueError("Unexpected WebRTC media section")
            kind, port, protocol, *formats = parts
            if not port.isascii() or not port.isdecimal() or int(port) > 65535:
                raise ValueError("Invalid WebRTC media port")
            if int(port) == 0:
                disabled.add(kind)
            if kind == "application" and (
                "SCTP" not in protocol.split("/") or "webrtc-datachannel" not in formats
            ):
                raise ValueError("Expected a WebRTC data channel")
            section = kind
            directions[kind] = ""
        elif line == "a=bundle-only" and not answer:
            # Port 0 here means "on the first section's transport" (RFC 8843),
            # as Firefox writes it under bundlePolicy "max-bundle".
            disabled.discard(section)
        elif line.startswith("a=") and line[2:] in _DIRECTIONS:
            if directions.get(section):
                raise ValueError("Conflicting WebRTC directions")
            directions[section] = line[2:]
    if disabled:
        raise ValueError("Disabled WebRTC media section")
    default = directions.pop("", "sendrecv")
    if len(directions) != len(expected):
        raise ValueError("Missing WebRTC media section")
    if any((value or default) != expected[kind] for kind, value in directions.items()):
        raise ValueError("Wrong WebRTC media direction")
    return tuple(directions)


@dataclass(frozen=True, slots=True)
class WebRTCAnswer:
    """Only the direct session ID and remote description go back to the caller."""

    session_id: str
    sdp: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class WebRTCOffer:
    """Validate the peer's offer against server permission before signaling.

    Set ``video=True`` only for a caller authorized to share one video track.
    The default admits only bidirectional audio and an event channel.
    """

    sdp: str = field(repr=False)
    video: bool = field(default=False, kw_only=True)
    _order: tuple[str, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.video, bool):
            raise ValueError("WebRTC video permission must be a boolean")
        object.__setattr__(self, "_order", _media(self.sdp, self.video, answer=False))

    def accept(self, session_id: str, sdp: str) -> WebRTCAnswer:
        """Reject an incomplete answer or a downgrade of the requested media."""
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("Missing WebRTC session ID")
        if _media(sdp, self.video, answer=True) != self._order:
            raise ValueError("WebRTC media order differs from the offer")
        return WebRTCAnswer(session_id, sdp)
