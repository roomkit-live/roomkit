"""Compatibility imports for browser calls. Install roomkit-providers[fastrtc]."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_voice_transport as _require_voice_transport

with _require_voice_transport("fastrtc"):
    from roomkit_providers.voice import (
        FastRTCRealtimeTransport,
        mount_fastrtc_realtime,
    )

__all__ = ["FastRTCRealtimeTransport", "mount_fastrtc_realtime"]

_deprecate_provider_exports(
    globals(),
    {name: "roomkit_providers.voice." + name for name in __all__},
)
