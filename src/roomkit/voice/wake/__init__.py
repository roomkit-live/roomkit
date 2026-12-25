"""Wake words: wait for a phrase on a shared microphone, then open a session.

The source, the marks and the replay are RFC §12.12's
(:mod:`roomkit.voice.capture`). :class:`WakeWordListener` waits, a
:class:`WakeWordDetector` recognizes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.voice.wake.base import WakeWordDetection, WakeWordDetector
from roomkit.voice.wake.listener import WakeWord, WakeWordListener

if TYPE_CHECKING:
    from roomkit.voice.wake.sherpa_onnx import SherpaOnnxWakeWordConfig, SherpaOnnxWakeWordDetector
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "SherpaOnnxWakeWordConfig": "roomkit.voice.wake.sherpa_onnx",
            "SherpaOnnxWakeWordDetector": "roomkit.voice.wake.sherpa_onnx",
        },
    )

__all__ = [
    "SherpaOnnxWakeWordConfig",
    "SherpaOnnxWakeWordDetector",
    "WakeWord",
    "WakeWordDetection",
    "WakeWordDetector",
    "WakeWordListener",
]

_deprecate_provider_exports(
    globals(),
    {
        "SherpaOnnxWakeWordConfig": "roomkit_providers.pipeline.wake.SherpaOnnxWakeWordConfig",
        "SherpaOnnxWakeWordDetector": "roomkit_providers.pipeline.wake.SherpaOnnxWakeWordDetector",
    },
)
