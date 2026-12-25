"""Compatibility imports for the optional voice transports."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_voice_transport as _require_voice_transport

with _require_voice_transport():
    from roomkit_providers.voice import (
        TWILIO_SAMPLE_RATE,
        TwilioWebSocketBackend,
    )

__all__ = ["TWILIO_SAMPLE_RATE", "TwilioWebSocketBackend"]


_deprecate_provider_exports(
    globals(),
    {
        "TwilioWebSocketBackend": "roomkit_providers.voice.TwilioWebSocketBackend",
        "TWILIO_SAMPLE_RATE": "roomkit_providers.voice.TWILIO_SAMPLE_RATE",
    },
)
