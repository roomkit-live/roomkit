"""Compatibility imports for the browser video transport."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_video_provider as _require_video_provider

with _require_video_provider("websocket-video", minimum="0.27.0"):
    from roomkit_providers.video import WebSocketVideoBackend, mount_websocket_video

__all__ = ["WebSocketVideoBackend", "mount_websocket_video"]

_deprecate_provider_exports(
    globals(),
    {
        "WebSocketVideoBackend": "roomkit_providers.video.WebSocketVideoBackend",
        "mount_websocket_video": "roomkit_providers.video.mount_websocket_video",
    },
)
