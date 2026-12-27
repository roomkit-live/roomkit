"""Compatibility imports for the original realtime constructor."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_realtime_client as _require_realtime_client

with _require_realtime_client():
    from roomkit_providers.realtime._compat.xai.realtime import (
        XAI_VOICES,
        XAIRealtimeConfig,
        XAIRealtimeProvider,
    )

__all__ = ["XAIRealtimeProvider", "XAIRealtimeConfig", "XAI_VOICES"]

_deprecate_provider_exports(
    globals(),
    {
        "XAIRealtimeProvider": "roomkit_providers.realtime.xai.XAIRealtimeProvider",
        "XAIRealtimeConfig": "roomkit_providers.realtime.xai.XAIRealtimeConfig",
    },
)
