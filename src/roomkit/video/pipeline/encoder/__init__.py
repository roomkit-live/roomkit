"""Video encoder pipeline stage."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.video.pipeline.encoder.base import VideoEncoderProvider

if TYPE_CHECKING:
    from roomkit.video.pipeline.encoder.pyav import PyAVVideoEncoder
else:
    __getattr__ = lazy_exports(
        __name__, {"PyAVVideoEncoder": "roomkit.video.pipeline.encoder.pyav"}
    )

__all__ = [
    "PyAVVideoEncoder",
    "VideoEncoderProvider",
]


_deprecate_provider_exports(
    globals(),
    {
        "PyAVVideoEncoder": "roomkit_providers.video.PyAVVideoEncoder",
    },
)
