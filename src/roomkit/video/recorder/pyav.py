"""Compatibility import for PyAVVideoRecorder."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_video_provider as _require_video_provider

with _require_video_provider("video"):
    from roomkit_providers.video import PyAVVideoRecorder

__all__ = ["PyAVVideoRecorder"]

_deprecate_provider_exports(
    globals(), {"PyAVVideoRecorder": "roomkit_providers.video.PyAVVideoRecorder"}
)
