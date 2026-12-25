"""Compatibility imports for the optional voice transports."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_voice_transport as _require_voice_transport

with _require_voice_transport("sip"):
    from roomkit_providers.voice import (
        AuthResolver,
        InviteFilter,
        InviteFilterDecision,
        SIPAuthMixin,
    )

__all__ = ["AuthResolver", "InviteFilter", "InviteFilterDecision", "SIPAuthMixin"]


_deprecate_provider_exports(
    globals(),
    {
        "AuthResolver": "roomkit_providers.voice.AuthResolver",
        "InviteFilter": "roomkit_providers.voice.InviteFilter",
        "InviteFilterDecision": "roomkit_providers.voice.InviteFilterDecision",
        "SIPAuthMixin": "roomkit_providers.voice.SIPAuthMixin",
    },
)
