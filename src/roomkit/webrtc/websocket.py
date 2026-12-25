"""Compatibility imports for browser calls. Install roomkit-providers[fastrtc]."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_voice_transport as _require_voice_transport

with _require_voice_transport("fastrtc"):
    from roomkit_providers.webrtc.websocket import (
        WebSocketDataChannel,
        WebSocketHandler,
        convert_to_mulaw,
        logger,
    )

__all__ = ["WebSocketDataChannel", "WebSocketHandler", "convert_to_mulaw", "logger"]

_deprecate_provider_exports(
    globals(),
    {name: "roomkit_providers.webrtc.websocket." + name for name in __all__},
)
