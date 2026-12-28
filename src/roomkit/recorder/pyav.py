"""Compatibility import for PyAVMediaRecorder."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_video_provider as _require_video_provider

with _require_video_provider("video"):
    from roomkit_providers.video import PyAVMediaRecorder

__all__ = ["PyAVMediaRecorder"]

_deprecate_provider_exports(
    globals(), {"PyAVMediaRecorder": "roomkit_providers.video.PyAVMediaRecorder"}
)
