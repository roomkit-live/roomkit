"""Video processing pipeline — pluggable stage orchestrator."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.video.pipeline.config import VideoPipelineConfig
from roomkit.video.pipeline.decoder import MockVideoDecoderProvider, VideoDecoderProvider
from roomkit.video.pipeline.engine import VideoPipeline
from roomkit.video.pipeline.filter import (
    FilterContext,
    FilterEvent,
    MockFaceTouchFilter,
    MockVideoFilterProvider,
    VideoFilterProvider,
)
from roomkit.video.pipeline.resizer import MockVideoResizerProvider, VideoResizerProvider
from roomkit.video.pipeline.transform import MockVideoTransformProvider, VideoTransformProvider

if TYPE_CHECKING:
    from roomkit.video.pipeline.filter.censor import CensorVideoFilter
    from roomkit.video.pipeline.filter.mediapipe_face_touch import (
        FaceTouchConfig,
        FaceTouchFilter,
        FaceTouchSensitivity,
        FaceZone,
    )
    from roomkit.video.pipeline.filter.watermark import WatermarkFilter
    from roomkit.video.pipeline.filter.yolo import YOLODetectorFilter
    from roomkit.video.pipeline.transform.effects import VideoEffectTransform
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "FaceTouchConfig": "roomkit.video.pipeline.filter.mediapipe_face_touch",
            "FaceTouchFilter": "roomkit.video.pipeline.filter.mediapipe_face_touch",
            "FaceTouchSensitivity": "roomkit.video.pipeline.filter.mediapipe_face_touch",
            "FaceZone": "roomkit.video.pipeline.filter.mediapipe_face_touch",
            "YOLODetectorFilter": "roomkit.video.pipeline.filter.yolo",
            "CensorVideoFilter": "roomkit.video.pipeline.filter.censor",
            "WatermarkFilter": "roomkit.video.pipeline.filter.watermark",
            "VideoEffectTransform": "roomkit.video.pipeline.transform.effects",
        },
    )

__all__ = [
    "CensorVideoFilter",
    "FaceTouchConfig",
    "FaceTouchFilter",
    "FaceTouchSensitivity",
    "FaceZone",
    "FilterContext",
    "FilterEvent",
    "MockFaceTouchFilter",
    "MockVideoDecoderProvider",
    "MockVideoFilterProvider",
    "MockVideoResizerProvider",
    "MockVideoTransformProvider",
    "VideoDecoderProvider",
    "VideoEffectTransform",
    "VideoFilterProvider",
    "VideoPipeline",
    "VideoPipelineConfig",
    "VideoResizerProvider",
    "VideoTransformProvider",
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
        "CensorVideoFilter": "roomkit_providers.video.CensorVideoFilter",
        "WatermarkFilter": "roomkit_providers.video.WatermarkFilter",
        "VideoEffectTransform": "roomkit_providers.video.VideoEffectTransform",
    },
)
