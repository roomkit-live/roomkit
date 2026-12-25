"""Compatibility imports for the optional voice transports."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_voice_transport as _require_voice_transport

with _require_voice_transport("webtransport"):
    from roomkit_providers.voice import (
        WebTransportBackend,
        WebTransportConnectRequest,
    )

__all__ = ["WebTransportBackend", "WebTransportConnectRequest"]


_deprecate_provider_exports(
    globals(),
    {
        "WebTransportBackend": "roomkit_providers.voice.WebTransportBackend",
        "WebTransportConnectRequest": "roomkit_providers.voice.WebTransportConnectRequest",
    },
)
