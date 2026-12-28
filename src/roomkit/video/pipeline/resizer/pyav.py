"""Compatibility import for PyAVVideoResizer."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_video_provider as _require_video_provider

with _require_video_provider("video"):
    from roomkit_providers.video import PyAVVideoResizer

__all__ = ["PyAVVideoResizer"]

_deprecate_provider_exports(
    globals(), {"PyAVVideoResizer": "roomkit_providers.video.PyAVVideoResizer"}
)
