"""Compatibility import for MuseTalkAvatarProvider."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_video_provider as _require_video_provider

with _require_video_provider("musetalk", minimum="0.27.0"):
    from roomkit_providers.video import MuseTalkAvatarProvider

__all__ = ["MuseTalkAvatarProvider"]

_deprecate_provider_exports(
    globals(),
    {"MuseTalkAvatarProvider": "roomkit_providers.video.MuseTalkAvatarProvider"},
)
