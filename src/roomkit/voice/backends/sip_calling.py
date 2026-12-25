"""Compatibility imports for the optional voice transports."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_voice_transport as _require_voice_transport

with _require_voice_transport("sip"):
    from roomkit_providers.voice import (
        SIPCallingMixin,
    )

__all__ = ["SIPCallingMixin"]


_deprecate_provider_exports(
    globals(), {"SIPCallingMixin": "roomkit_providers.voice.SIPCallingMixin"}
)
