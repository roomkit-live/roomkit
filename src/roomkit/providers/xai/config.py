"""Compatibility exports for roomkit-providers."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_vendor_package

with require_vendor_package():
    from roomkit_providers.image.xai import XAIImageConfig as XAIImageConfig
    from roomkit_providers.llm.xai import XAIConfig as XAIConfig

if TYPE_CHECKING:
    from roomkit.providers.xai.realtime import XAIRealtimeConfig as XAIRealtimeConfig
else:
    __getattr__ = lazy_exports(__name__, {"XAIRealtimeConfig": "roomkit.providers.xai.realtime"})

_deprecate_provider_exports(
    globals(), {"XAIRealtimeConfig": "roomkit_providers.realtime.xai.XAIRealtimeConfig"}
)
