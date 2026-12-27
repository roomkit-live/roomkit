"""Compatibility imports for the original DeepgramAgent client."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_realtime_client as _require_realtime_client

with _require_realtime_client("0.22.0"):
    from roomkit_providers.realtime._compat.deepgram.realtime import (
        DeepgramAgentConfig,
        DeepgramAgentProvider,
    )

__all__ = ["DeepgramAgentConfig", "DeepgramAgentProvider"]

_deprecate_provider_exports(
    globals(),
    {name: f"roomkit_providers.realtime.deepgram.{name}" for name in __all__},
)
