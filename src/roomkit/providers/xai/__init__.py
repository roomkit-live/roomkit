"""Native xAI chat, image generation and optional realtime speech."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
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
