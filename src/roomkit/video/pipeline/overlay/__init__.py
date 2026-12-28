"""Rich video overlays — text, images, and tables on live video frames."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.video.pipeline.overlay.base import Overlay, OverlayPosition, OverlayRenderer
from roomkit.video.pipeline.overlay.filter import OverlayFilter
from roomkit.video.pipeline.overlay.mock import MockOverlayRenderer
from roomkit.video.pipeline.overlay.subtitle import SUBTITLE_OVERLAY_ID, SubtitleManager

if TYPE_CHECKING:
    from roomkit.video.pipeline.overlay.image import ImageOverlayRenderer
    from roomkit.video.pipeline.overlay.rich import RichOverlayRenderer
    from roomkit.video.pipeline.overlay.subtitle import subtitle_overlay
    from roomkit.video.pipeline.overlay.text import TextOverlayRenderer
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "ImageOverlayRenderer": "roomkit.video.pipeline.overlay.image",
            "RichOverlayRenderer": "roomkit.video.pipeline.overlay.rich",
            "TextOverlayRenderer": "roomkit.video.pipeline.overlay.text",
            "subtitle_overlay": "roomkit.video.pipeline.overlay.subtitle",
        },
    )

__all__ = [
    "ImageOverlayRenderer",
    "MockOverlayRenderer",
    "Overlay",
    "OverlayFilter",
    "OverlayPosition",
    "OverlayRenderer",
    "RichOverlayRenderer",
    "SUBTITLE_OVERLAY_ID",
    "SubtitleManager",
    "TextOverlayRenderer",
    "subtitle_overlay",
]

_deprecate_provider_exports(
    globals(),
    {
        "ImageOverlayRenderer": "roomkit_providers.video.ImageOverlayRenderer",
        "RichOverlayRenderer": "roomkit_providers.video.RichOverlayRenderer",
        "TextOverlayRenderer": "roomkit_providers.video.TextOverlayRenderer",
        "subtitle_overlay": "roomkit_providers.video.subtitle_overlay",
    },
)
