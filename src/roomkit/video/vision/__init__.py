"""Video vision (frame analysis) providers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.video.vision import _migration as _vision_tools
from roomkit.video.vision.base import FaceDetection, VisionProvider, VisionResult
from roomkit.video.vision.encode import frame_to_jpeg
from roomkit.video.vision.mock import MockVisionProvider

if TYPE_CHECKING:
    from roomkit.video.vision.gemini import GeminiVisionConfig, GeminiVisionProvider
    from roomkit.video.vision.openai import OpenAIVisionConfig, OpenAIVisionProvider
    from roomkit.video.vision.screen_input import ScreenInputTools
    from roomkit.video.vision.screen_tool import DescribeScreenTool, capture_screen_frame
    from roomkit.video.vision.webcam_tool import (
        DescribeWebcamTool,
        ListWebcamsTool,
        WebcamInfo,
        capture_webcam_frame,
        list_webcams,
        save_frame,
    )
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            **_vision_tools.MODULES,
            "GeminiVisionConfig": "roomkit.video.vision.gemini",
            "GeminiVisionProvider": "roomkit.video.vision.gemini",
            "OpenAIVisionConfig": "roomkit.video.vision.openai",
            "OpenAIVisionProvider": "roomkit.video.vision.openai",
        },
    )

__all__ = [
    "DescribeScreenTool",
    "DescribeWebcamTool",
    "ListWebcamsTool",
    "ScreenInputTools",
    "WebcamInfo",
    "FaceDetection",
    "GeminiVisionConfig",
    "GeminiVisionProvider",
    "MockVisionProvider",
    "OpenAIVisionConfig",
    "OpenAIVisionProvider",
    "VisionProvider",
    "VisionResult",
    "capture_screen_frame",
    "capture_webcam_frame",
    "frame_to_jpeg",
    "list_webcams",
    "save_frame",
]

_deprecate_provider_exports(
    globals(),
    {
        **_vision_tools.REPLACEMENTS,
        "GeminiVisionConfig": "roomkit_providers.vision.gemini.GeminiVisionConfig",
        "GeminiVisionProvider": "roomkit_providers.vision.gemini.GeminiVision",
        "OpenAIVisionConfig": "roomkit_providers.vision.openai.OpenAIVisionConfig",
        "OpenAIVisionProvider": "roomkit_providers.vision.openai.OpenAIVision",
    },
)
