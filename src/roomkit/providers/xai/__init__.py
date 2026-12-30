"""Native xAI chat, image generation and optional realtime speech."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

if TYPE_CHECKING:
    from roomkit.providers.xai.ai import XAIAIProvider
    from roomkit.providers.xai.config import XAIConfig, XAIImageConfig
    from roomkit.providers.xai.image import XAIImageProvider
    from roomkit.providers.xai.realtime import XAIRealtimeConfig, XAIRealtimeProvider
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "XAIAIProvider": "roomkit.providers.xai.ai",
            "XAIConfig": "roomkit.providers.xai.config",
            "XAIImageConfig": "roomkit.providers.xai.config",
            "XAIImageProvider": "roomkit.providers.xai.image",
            "XAIRealtimeConfig": "roomkit.providers.xai.realtime",
            "XAIRealtimeProvider": "roomkit.providers.xai.realtime",
        },
    )


__all__ = [
    "XAIAIProvider",
    "XAIConfig",
    "XAIImageConfig",
    "XAIImageProvider",
    "XAIRealtimeConfig",
    "XAIRealtimeProvider",
]

_deprecate_provider_exports(
    globals(),
    {
        "XAIRealtimeConfig": "roomkit_providers.realtime.xai.XAIRealtimeConfig",
        "XAIRealtimeProvider": "roomkit_providers.realtime.xai.XAIRealtimeProvider",
        "XAIAIProvider": "roomkit_providers.llm.xai.XAI",
        "XAIConfig": "roomkit_providers.llm.xai.XAIConfig",
        "XAIImageConfig": "roomkit_providers.image.xai.XAIImageConfig",
        "XAIImageProvider": "roomkit_providers.image.xai.XAIImage",
    },
)
