"""Compatibility imports for the original realtime constructor."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_realtime_client as _require_realtime_client

with _require_realtime_client():
    from roomkit_providers.realtime._compat.qwen.qwen import (
        QwenLiveConfig,
        QwenLiveProvider,
    )

__all__ = ["QwenLiveProvider", "QwenLiveConfig"]

_deprecate_provider_exports(
    globals(),
    {
        "QwenLiveProvider": "roomkit_providers.realtime.qwen.QwenLiveProvider",
        "QwenLiveConfig": "roomkit_providers.realtime.qwen.QwenLiveConfig",
    },
)
