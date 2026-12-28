"""Compatibility import for PyAVVideoEncoder."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_video_provider as _require_video_provider

with _require_video_provider("video"):
    from roomkit_providers.video import PyAVVideoEncoder

__all__ = ["PyAVVideoEncoder"]

_deprecate_provider_exports(
    globals(), {"PyAVVideoEncoder": "roomkit_providers.video.PyAVVideoEncoder"}
)
