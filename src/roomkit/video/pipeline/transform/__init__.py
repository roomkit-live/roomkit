"""Video transform pipeline stage."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.video.pipeline.transform.base import VideoTransformProvider
from roomkit.video.pipeline.transform.mock import MockVideoTransformProvider

if TYPE_CHECKING:
    from roomkit.video.pipeline.transform.effects import VideoEffectTransform
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "VideoEffectTransform": "roomkit.video.pipeline.transform.effects",
        },
    )

__all__ = [
    "MockVideoTransformProvider",
    "VideoEffectTransform",
    "VideoTransformProvider",
]

_deprecate_provider_exports(
    globals(),
    {
        "VideoEffectTransform": "roomkit_providers.video.VideoEffectTransform",
    },
)
