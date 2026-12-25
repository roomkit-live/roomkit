"""Compatibility imports for browser calls. Install roomkit-providers[fastrtc]."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_voice_transport as _require_voice_transport

with _require_voice_transport("fastrtc"):
    from roomkit_providers.webrtc.webrtc_connection_mixin import (
        OutputQueue,
        P,
        R,
        Track,
        WebRTCConnectionMixin,
        logger,
    )

__all__ = ["OutputQueue", "P", "R", "Track", "WebRTCConnectionMixin", "logger"]

_deprecate_provider_exports(
    globals(),
    {name: "roomkit_providers.webrtc.webrtc_connection_mixin." + name for name in __all__},
)
