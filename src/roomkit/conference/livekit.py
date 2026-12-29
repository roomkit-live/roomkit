"""Compatibility imports from roomkit_providers.conference."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_stream_provider as _require_stream_provider

with _require_stream_provider("conference", "livekit"):
    from roomkit_providers.conference import (
        LiveKitConferenceBackend,
        LiveKitConfig,
        VoicePublicationError,
    )

__all__ = ["LiveKitConferenceBackend", "LiveKitConfig", "VoicePublicationError"]

_deprecate_provider_exports(
    globals(),
    {
        "LiveKitConferenceBackend": "roomkit_providers.conference.LiveKitConferenceBackend",
        "LiveKitConfig": "roomkit_providers.conference.LiveKitConfig",
        "VoicePublicationError": "roomkit_providers.conference.VoicePublicationError",
    },
)
