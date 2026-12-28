"""Compatibility imports for ImageOverlayRenderer."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_video_provider as _require_video_provider

with _require_video_provider("local-video", minimum="0.26.0"):
    from roomkit_providers.video import ImageOverlayRenderer

__all__ = ["ImageOverlayRenderer"]

_deprecate_provider_exports(
    globals(),
    {
        "ImageOverlayRenderer": "roomkit_providers.video.ImageOverlayRenderer",
    },
)
