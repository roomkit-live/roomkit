"""Video filter pipeline stage."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.video.pipeline.filter.base import FilterContext, FilterEvent, VideoFilterProvider
from roomkit.video.pipeline.filter.mock import MockVideoFilterProvider
from roomkit.video.pipeline.filter.mock_face_touch import MockFaceTouchFilter

if TYPE_CHECKING:
    from roomkit.video.pipeline.filter.mediapipe_face_touch import (
        FaceTouchConfig,
        FaceTouchFilter,
        FaceTouchSensitivity,
        FaceZone,
    )
    from roomkit.video.pipeline.filter.watermark import WatermarkFilter
    from roomkit.video.pipeline.filter.yolo import YOLODetectorFilter
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "FaceTouchConfig": "roomkit.video.pipeline.filter.mediapipe_face_touch",
            "FaceTouchFilter": "roomkit.video.pipeline.filter.mediapipe_face_touch",
            "FaceTouchSensitivity": "roomkit.video.pipeline.filter.mediapipe_face_touch",
            "FaceZone": "roomkit.video.pipeline.filter.mediapipe_face_touch",
            "YOLODetectorFilter": "roomkit.video.pipeline.filter.yolo",
            "WatermarkFilter": "roomkit.video.pipeline.filter.watermark",
        },
    )

__all__ = [
    "FaceTouchConfig",
    "FaceTouchFilter",
    "FaceTouchSensitivity",
    "FaceZone",
    "FilterContext",
    "FilterEvent",
    "MockFaceTouchFilter",
    "MockVideoFilterProvider",
    "VideoFilterProvider",
    "WatermarkFilter",
    "YOLODetectorFilter",
]

_deprecate_provider_exports(
    globals(),
    {
        "FaceTouchConfig": "roomkit_providers.video.FaceTouchConfig",
        "FaceTouchFilter": "roomkit_providers.video.FaceTouchFilter",
        "FaceTouchSensitivity": "roomkit_providers.video.FaceTouchSensitivity",
        "FaceZone": "roomkit_providers.video.FaceZone",
        "YOLODetectorFilter": "roomkit_providers.video.YOLODetectorFilter",
        "WatermarkFilter": "roomkit_providers.video.WatermarkFilter",
    },
)
