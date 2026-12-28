"""Compatibility imports for FaceTouchConfig, FaceTouchFilter, FaceTouchSensitivity, FaceZone."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_video_provider as _require_video_provider

with _require_video_provider("mediapipe", minimum="0.26.0"):
    from roomkit_providers.video import (
        FaceTouchConfig,
        FaceTouchFilter,
        FaceTouchSensitivity,
        FaceZone,
    )

__all__ = ["FaceTouchConfig", "FaceTouchFilter", "FaceTouchSensitivity", "FaceZone"]

_deprecate_provider_exports(
    globals(),
    {
        "FaceTouchConfig": "roomkit_providers.video.FaceTouchConfig",
        "FaceTouchFilter": "roomkit_providers.video.FaceTouchFilter",
        "FaceTouchSensitivity": "roomkit_providers.video.FaceTouchSensitivity",
        "FaceZone": "roomkit_providers.video.FaceZone",
    },
)
