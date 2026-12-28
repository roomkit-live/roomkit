"""Compatibility import for ScreenCaptureBackend."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_video_provider as _require_video_provider

with _require_video_provider("screen-capture", minimum="0.25.0"):
    from roomkit_providers.video import ScreenCaptureBackend

__all__ = ["ScreenCaptureBackend"]

_deprecate_provider_exports(
    globals(), {"ScreenCaptureBackend": "roomkit_providers.video.ScreenCaptureBackend"}
)
