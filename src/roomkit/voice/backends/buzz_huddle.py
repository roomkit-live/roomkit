"""Compatibility imports for the optional voice transports."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_voice_transport as _require_voice_transport

with _require_voice_transport("buzz"):
    from roomkit_providers.voice import (
        BuzzHuddleBackend,
        BuzzHuddleWatcher,
    )

__all__ = ["BuzzHuddleBackend", "BuzzHuddleWatcher"]


_deprecate_provider_exports(
    globals(),
    {
        "BuzzHuddleBackend": "roomkit_providers.voice.BuzzHuddleBackend",
        "BuzzHuddleWatcher": "roomkit_providers.voice.BuzzHuddleWatcher",
    },
)
