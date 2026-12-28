"""Video avatar — lip-synced talking head generation from audio."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.video.avatar.base import AvatarProvider
from roomkit.video.avatar.mock import MockAvatarProvider

if TYPE_CHECKING:
    from roomkit.video.avatar.musetalk import MuseTalkAvatarProvider
    from roomkit.video.avatar.websocket import WebSocketAvatarProvider
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "MuseTalkAvatarProvider": "roomkit.video.avatar.musetalk",
            "WebSocketAvatarProvider": "roomkit.video.avatar.websocket",
        },
    )

__all__ = [
    "AvatarProvider",
    "MockAvatarProvider",
    "MuseTalkAvatarProvider",
    "WebSocketAvatarProvider",
]

_deprecate_provider_exports(
    globals(),
    {
        "MuseTalkAvatarProvider": "roomkit_providers.video.MuseTalkAvatarProvider",
        "WebSocketAvatarProvider": "roomkit_providers.video.WebSocketAvatarProvider",
    },
)
