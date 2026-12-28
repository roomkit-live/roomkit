"""Compatibility imports for WatermarkFilter."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_video_provider as _require_video_provider

with _require_video_provider("local-video", minimum="0.26.0"):
    from roomkit_providers.video import WatermarkFilter

__all__ = ["WatermarkFilter"]

_deprecate_provider_exports(
    globals(),
    {
        "WatermarkFilter": "roomkit_providers.video.WatermarkFilter",
    },
)
