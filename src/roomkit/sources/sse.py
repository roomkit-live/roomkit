"""Compatibility imports from roomkit_providers.sources.sse."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_stream_provider as _require_stream_provider

with _require_stream_provider("sources.sse"):
    from roomkit_providers.sources.sse import SSEEventParser, SSESource, default_json_parser

__all__ = ["SSESource", "SSEEventParser", "default_json_parser"]

_deprecate_provider_exports(
    globals(),
    {
        "SSESource": "roomkit_providers.sources.sse.SSESource",
        "SSEEventParser": "roomkit_providers.sources.sse.SSEEventParser",
        "default_json_parser": "roomkit_providers.sources.sse.default_json_parser",
    },
)
