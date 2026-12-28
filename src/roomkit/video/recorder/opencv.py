"""Compatibility import for OpenCVVideoRecorder."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_video_provider as _require_video_provider

with _require_video_provider("local-video"):
    from roomkit_providers.video import OpenCVVideoRecorder

__all__ = ["OpenCVVideoRecorder"]

_deprecate_provider_exports(
    globals(), {"OpenCVVideoRecorder": "roomkit_providers.video.OpenCVVideoRecorder"}
)
