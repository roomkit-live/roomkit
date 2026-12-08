"""Wake words: wait for a phrase on a shared microphone, then open a session.

The source, the marks and the replay are RFC §12.12's
(:mod:`roomkit.voice.capture`). :class:`WakeWordListener` waits, a
:class:`WakeWordDetector` recognizes.
"""

from __future__ import annotations

from roomkit.voice.wake.base import WakeWordDetection, WakeWordDetector
from roomkit.voice.wake.listener import WakeWord, WakeWordListener
from roomkit.voice.wake.sherpa_onnx import SherpaOnnxWakeWordConfig, SherpaOnnxWakeWordDetector

__all__ = [
    "SherpaOnnxWakeWordConfig",
    "SherpaOnnxWakeWordDetector",
    "WakeWord",
    "WakeWordDetection",
    "WakeWordDetector",
    "WakeWordListener",
]
