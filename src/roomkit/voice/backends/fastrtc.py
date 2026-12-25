"""Compatibility imports for browser calls. Install roomkit-providers[fastrtc]."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_voice_transport as _require_voice_transport
from roomkit.voice import AuthCallback, auth_context

with _require_voice_transport("fastrtc"):
    from roomkit_providers.voice import (
        FastRTCVoiceBackend,
        mount_fastrtc_voice,
    )

__all__ = ["AuthCallback", "auth_context", "FastRTCVoiceBackend", "mount_fastrtc_voice"]

_deprecate_provider_exports(
    globals(),
    {
        **{
            name: "roomkit_providers.voice." + name
            for name in __all__
            if name not in ("auth_context", "AuthCallback")
        },
        "auth_context": "roomkit.voice.auth_context",
        "AuthCallback": "roomkit.voice.AuthCallback",
    },
)
