"""Applications can migrate the browser transports one import at a time."""

import importlib
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("path", "names"),
    [
        ("roomkit.voice.backends", ("FastRTCVoiceBackend", "mount_fastrtc_voice")),
        ("roomkit.video.backends", ("FastRTCVideoBackend", "mount_fastrtc_av")),
        ("roomkit.voice.realtime", ("FastRTCRealtimeTransport", "mount_fastrtc_realtime")),
        ("roomkit.voice.backends.fastrtc", ("FastRTCVoiceBackend", "mount_fastrtc_voice")),
        ("roomkit.video.backends.fastrtc", ("FastRTCVideoBackend", "mount_fastrtc_av")),
        (
            "roomkit.voice.realtime.fastrtc_transport",
            ("FastRTCRealtimeTransport", "mount_fastrtc_realtime"),
        ),
    ],
)
def test_browser_transport_imports(path: str, names: tuple[str, ...]) -> None:
    from roomkit_providers import voice

    if ".realtime" in path:
        pytest.importorskip("aiortc")
    previous = importlib.import_module(path)
    for name in names:
        with pytest.warns(FutureWarning, match=f"from roomkit_providers.voice import {name}"):
            assert getattr(previous, name) is getattr(voice, name)


def test_streams_and_callbacks_share_the_same_connection_context() -> None:
    pytest.importorskip("aiortc")
    from roomkit_providers import webrtc

    from roomkit import webrtc as old

    for name in old.__all__:
        with pytest.warns(FutureWarning, match="roomkit_providers.webrtc"):
            assert getattr(old, name) is getattr(webrtc, name)
    with pytest.warns(FutureWarning, match="roomkit_providers.webrtc.utils"):
        from roomkit.webrtc.utils import current_context

    assert current_context is webrtc.current_context


def test_browser_install_hint_is_lazy_and_specific() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from types import ModuleType
sys.modules["roomkit_providers.voice"] = ModuleType("roomkit_providers.voice")
sys.modules["roomkit_providers.webrtc"] = None
from roomkit.voice import VoiceBackend, backends, realtime
from roomkit.video import backends as video
assert issubclass(backends.MockVoiceBackend, VoiceBackend)
assert "aiortc" not in sys.modules and "gradio" not in sys.modules
for package, name in [(backends, "FastRTCVoiceBackend"), (video, "FastRTCVideoBackend"),
                      (realtime, "FastRTCRealtimeTransport")]:
    try:
        getattr(package, name)
    except ImportError as exc:
        assert "roomkit-providers[fastrtc]>=0.19.0" in str(exc), exc
    else:
        raise AssertionError(f"{name} accepted without providers")
""",
        ],
        check=True,
    )
