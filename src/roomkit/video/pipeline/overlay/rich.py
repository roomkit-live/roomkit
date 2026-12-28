"""Compatibility imports for RichOverlayRenderer."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_video_provider as _require_video_provider

with _require_video_provider("video-overlay", minimum="0.26.0"):
    from roomkit_providers.video import RichOverlayRenderer

__all__ = ["RichOverlayRenderer"]

_deprecate_provider_exports(
    globals(),
    {
        "RichOverlayRenderer": "roomkit_providers.video.RichOverlayRenderer",
    },
)
