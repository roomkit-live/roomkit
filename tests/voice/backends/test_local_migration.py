"""Old device imports resolve lazily to the optional local audio provider."""

import importlib
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("module", "name"),
    [
        ("roomkit.voice", "LocalMicSource"),
        ("roomkit.voice.capture", "LocalMicSource"),
        ("roomkit.voice.capture.local", "LocalMicSource"),
        ("roomkit.voice.backends", "LocalAudioBackend"),
        ("roomkit.voice.backends.local", "LocalAudioBackend"),
    ],
)
def test_device_import_warns_at_the_call_site(module: str, name: str) -> None:
    from roomkit_providers import local_audio

    previous = importlib.import_module(module)
    with pytest.warns(FutureWarning) as caught:
        assert getattr(previous, name) is getattr(local_audio, name)
    assert len(caught) == 1
    assert Path(caught[0].filename) == Path(__file__)
    assert f"from roomkit_providers.local_audio import {name}" in str(caught[0].message)


def test_both_session_modes_use_the_same_backend() -> None:
    from roomkit_providers.local_audio import LocalAudioBackend

    from roomkit.voice import get_local_audio_backend, get_local_audio_transport

    assert get_local_audio_backend() is LocalAudioBackend
    assert get_local_audio_transport() is LocalAudioBackend


@pytest.mark.parametrize("installed", [False, True])
def test_only_the_device_import_requires_the_provider(installed: bool) -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from types import ModuleType
if sys.argv[1] == "True":
    sys.modules["roomkit_providers"] = ModuleType("roomkit_providers")
else:
    sys.modules["roomkit_providers"] = None
from roomkit.voice import VoiceBackend, AudioCaptureSource
from roomkit.voice.backends import MockVoiceBackend
from roomkit.voice.capture import MockCaptureSource
import roomkit.voice
assert issubclass(MockVoiceBackend, VoiceBackend)
assert issubclass(MockCaptureSource, AudioCaptureSource)
assert "sounddevice" not in sys.modules
for package, name in [
    (roomkit.voice, "LocalMicSource"),
    (roomkit.voice.capture, "LocalMicSource"),
    (roomkit.voice.backends, "LocalAudioBackend"),
]:
    try:
        getattr(package, name)
    except ImportError as exc:
        assert "roomkit-providers[local-audio]>=0.16.0" in str(exc), exc
    else:
        raise AssertionError(f"{name} accepted without providers")
""",
            str(installed),
        ],
        check=True,
    )
