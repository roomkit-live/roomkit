"""Compatibility imports for the optional voice transports."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_voice_transport as _require_voice_transport

with _require_voice_transport("sip"):
    from roomkit_providers.voice import (
        PT_G722,
        PT_PCMA,
        PT_PCMU,
        SIPVoiceBackend,
    )

__all__ = ["PT_G722", "PT_PCMA", "PT_PCMU", "SIPVoiceBackend"]


_deprecate_provider_exports(
    globals(),
    {
        "SIPVoiceBackend": "roomkit_providers.voice.SIPVoiceBackend",
        "PT_G722": "roomkit_providers.voice.PT_G722",
        "PT_PCMA": "roomkit_providers.voice.PT_PCMA",
        "PT_PCMU": "roomkit_providers.voice.PT_PCMU",
    },
)
