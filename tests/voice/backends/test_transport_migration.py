"""Legacy transport imports preserve their type and report the new path."""

import importlib
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("module", "name"),
    [
        ("roomkit.voice.backends.rtp", "RTPVoiceBackend"),
        ("roomkit.voice.backends.sip", "SIPVoiceBackend"),
        ("roomkit.voice.backends.sip", "PT_G722"),
        ("roomkit.voice.backends.sip", "PT_PCMA"),
        ("roomkit.voice.backends.sip", "PT_PCMU"),
        ("roomkit.voice.backends.sip_auth", "AuthResolver"),
        ("roomkit.voice.backends.sip_auth", "InviteFilter"),
        ("roomkit.voice.backends.sip_auth", "InviteFilterDecision"),
        ("roomkit.voice.backends.sip_auth", "SIPAuthMixin"),
        ("roomkit.voice.backends.sip_audio", "SIPAudioMixin"),
        ("roomkit.voice.backends.sip_calling", "SIPCallingMixin"),
        ("roomkit.voice.backends.buzz_huddle", "BuzzHuddleBackend"),
        ("roomkit.voice.backends.buzz_huddle", "BuzzHuddleWatcher"),
        ("roomkit.voice.backends.twilio_ws", "TwilioWebSocketBackend"),
        ("roomkit.voice.backends.twilio_ws", "TWILIO_SAMPLE_RATE"),
        ("roomkit.voice.backends.webtransport", "WebTransportBackend"),
        ("roomkit.voice.backends.webtransport", "WebTransportConnectRequest"),
        ("roomkit.video.backends.rtp", "RTPVideoBackend"),
        ("roomkit.video.backends.sip", "SIPVideoBackend"),
        ("roomkit.voice.realtime.sip_transport", "SIPRealtimeTransport"),
        ("roomkit.voice.realtime.pacer", "OutboundAudioPacer"),
        ("roomkit.sources.buzz", "huddle_announcement_parser"),
        ("roomkit.sources.buzz", "KIND_HUDDLE_STARTED"),
        ("roomkit.voice.backends", "SIPVoiceBackend"),
        ("roomkit.voice.backends", "RTPVoiceBackend"),
        ("roomkit.voice.backends", "BuzzHuddleBackend"),
        ("roomkit.voice.backends", "BuzzHuddleWatcher"),
        ("roomkit.voice.backends", "WebTransportBackend"),
        ("roomkit.voice.backends", "TwilioWebSocketBackend"),
        ("roomkit.voice.backends", "PT_G722"),
        ("roomkit.voice.backends", "PT_PCMA"),
        ("roomkit.voice.backends", "PT_PCMU"),
        ("roomkit.video.backends", "SIPVideoBackend"),
        ("roomkit.video.backends", "RTPVideoBackend"),
        ("roomkit.voice.realtime", "SIPRealtimeTransport"),
        ("roomkit.sources", "huddle_announcement_parser"),
        ("roomkit.sources", "KIND_HUDDLE_STARTED"),
    ],
)
def test_transport_import_warns_at_the_call_site(module: str, name: str) -> None:
    from roomkit_providers import voice

    previous = importlib.import_module(module)
    with pytest.warns(FutureWarning) as caught:
        assert getattr(previous, name) is getattr(voice, name)
    assert len(caught) == 1
    assert Path(caught[0].filename) == Path(__file__)
    assert f"from roomkit_providers.voice import {name}" in str(caught[0].message)


def test_transport_factories_keep_the_same_types() -> None:
    from roomkit_providers import voice

    from roomkit import video
    from roomkit.voice import (
        get_buzz_huddle_backend,
        get_rtp_backend,
        get_sip_backend,
        get_webtransport_backend,
    )

    assert get_buzz_huddle_backend() is voice.BuzzHuddleBackend
    assert get_rtp_backend() is voice.RTPVoiceBackend
    assert get_sip_backend() is voice.SIPVoiceBackend
    assert get_webtransport_backend() is voice.WebTransportBackend
    assert video.get_rtp_video_backend() is voice.RTPVideoBackend
    assert video.get_sip_video_backend() is voice.SIPVideoBackend


@pytest.mark.parametrize("installed", [False, True])
def test_only_transport_access_requires_the_new_package(installed: bool) -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from types import ModuleType
sys.modules["roomkit_providers"] = ModuleType("roomkit_providers") if sys.argv[1]=="True" else None
from roomkit.voice import VoiceBackend, backends, realtime
from roomkit.video import backends as video
from roomkit import sources
assert issubclass(backends.MockVoiceBackend, VoiceBackend)
assert "aiortp" not in sys.modules and "aiosipua" not in sys.modules
for package, name, extra in [
    (backends, "RTPVoiceBackend", "[rtp]"),
    (backends, "SIPVoiceBackend", "[sip]"),
    (backends, "TwilioWebSocketBackend", ""),
    (backends, "WebTransportBackend", "[webtransport]"),
    (backends, "BuzzHuddleWatcher", "[buzz]"),
    (video, "SIPVideoBackend", "[sip]"),
    (video, "RTPVideoBackend", "[rtp]"),
    (realtime, "SIPRealtimeTransport", "[sip]"),
    (sources, "huddle_announcement_parser", "[buzz]"),
]:
    try:
        getattr(package, name)
    except ImportError as exc:
        assert f"roomkit-providers{extra}>=0.17.0" in str(exc), exc
    else:
        raise AssertionError(f"{name} accepted without providers")
""",
            str(installed),
        ],
        check=True,
    )
