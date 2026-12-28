"""Compatibility imports for CensorVideoFilter."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_video_provider as _require_video_provider

with _require_video_provider("", minimum="0.26.0"):
    from roomkit_providers.video import CensorVideoFilter

__all__ = ["CensorVideoFilter"]

_deprecate_provider_exports(
    globals(),
    {
        "CensorVideoFilter": "roomkit_providers.video.CensorVideoFilter",
    },
)
