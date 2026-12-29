"""Compatibility imports from roomkit_providers.voice."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_stream_provider as _require_stream_provider

with _require_stream_provider("voice", "websocket"):
    from roomkit_providers.voice import WebSocketRealtimeTransport

__all__ = ["WebSocketRealtimeTransport"]

_deprecate_provider_exports(
    globals(),
    {
        "WebSocketRealtimeTransport": "roomkit_providers.voice.WebSocketRealtimeTransport",
    },
)
