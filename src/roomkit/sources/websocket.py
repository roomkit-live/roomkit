"""Compatibility imports from roomkit_providers.sources.websocket."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_stream_provider as _require_stream_provider

with _require_stream_provider("sources.websocket", "websocket"):
    from roomkit_providers.sources.websocket import (
        MessageParser,
        WebSocketSource,
        default_json_parser,
    )

__all__ = ["WebSocketSource", "MessageParser", "default_json_parser"]

_deprecate_provider_exports(
    globals(),
    {
        "WebSocketSource": "roomkit_providers.sources.websocket.WebSocketSource",
        "MessageParser": "roomkit_providers.sources.websocket.MessageParser",
        "default_json_parser": "roomkit_providers.sources.websocket.default_json_parser",
    },
)
