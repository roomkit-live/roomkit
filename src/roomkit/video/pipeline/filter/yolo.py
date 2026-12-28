"""Compatibility imports for YOLODetectorFilter."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_video_provider as _require_video_provider

with _require_video_provider("yolo", minimum="0.26.0"):
    from roomkit_providers.video import YOLODetectorFilter

__all__ = ["YOLODetectorFilter"]

_deprecate_provider_exports(
    globals(),
    {
        "YOLODetectorFilter": "roomkit_providers.video.YOLODetectorFilter",
    },
)
