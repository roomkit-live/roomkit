"""Audio capture sources — device ownership detached from voice sessions."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.voice.capture.base import (
    DEFAULT_BACKLOG_SECONDS,
    AudioCaptureSource,
    CaptureFrameCallback,
    CaptureMark,
    CaptureSubscription,
)
from roomkit.voice.capture.mock import MockCaptureSource

if TYPE_CHECKING:
    from roomkit.voice.capture.local import LocalMicSource
else:
    __getattr__ = lazy_exports(__name__, {"LocalMicSource": "roomkit.voice.capture.local"})

__all__ = [
    "DEFAULT_BACKLOG_SECONDS",
    "AudioCaptureSource",
    "CaptureFrameCallback",
    "CaptureMark",
    "CaptureSubscription",
    "LocalMicSource",
    "MockCaptureSource",
]

_deprecate_provider_exports(
    globals(), {"LocalMicSource": "roomkit_providers.local_audio.LocalMicSource"}
)
