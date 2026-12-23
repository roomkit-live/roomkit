"""Native xAI chat, image generation and optional realtime speech."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.xai.ai import XAIAIProvider
from roomkit.providers.xai.config import XAIConfig, XAIImageConfig, XAIRealtimeConfig
from roomkit.providers.xai.image import XAIImageProvider

if TYPE_CHECKING:
    from roomkit.providers.xai.realtime import XAIRealtimeProvider
else:
    __getattr__ = lazy_exports(__name__, {"XAIRealtimeProvider": "roomkit.providers.xai.realtime"})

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
        "XAIAIProvider": "roomkit_providers.llm.xai.XAI",
        "XAIConfig": "roomkit_providers.llm.xai.XAIConfig",
        "XAIImageConfig": "roomkit_providers.image.xai.XAIImageConfig",
        "XAIImageProvider": "roomkit_providers.image.xai.XAIImage",
    },
)
