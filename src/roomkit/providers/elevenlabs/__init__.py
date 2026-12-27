"""Compatibility imports for the original ElevenLabsRealtime client."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_realtime_client as _require_realtime_client

with _require_realtime_client("0.22.0"):
    from roomkit.providers.elevenlabs.config import ElevenLabsRealtimeConfig
    from roomkit.providers.elevenlabs.realtime import ElevenLabsRealtimeProvider

__all__ = ["ElevenLabsRealtimeConfig", "ElevenLabsRealtimeProvider"]

_deprecate_provider_exports(
    globals(),
    {name: f"roomkit_providers.realtime.elevenlabs.{name}" for name in __all__},
)
