"""Compatibility import for WebSocketAvatarProvider."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_video_provider as _require_video_provider

with _require_video_provider("websocket-avatar", minimum="0.27.0"):
    from roomkit_providers.video import WebSocketAvatarProvider

__all__ = ["WebSocketAvatarProvider"]

_deprecate_provider_exports(
    globals(),
    {"WebSocketAvatarProvider": "roomkit_providers.video.WebSocketAvatarProvider"},
)
