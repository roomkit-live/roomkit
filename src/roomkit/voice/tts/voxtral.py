"""Compatibility imports for voxtral speech synthesis."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.ai import ProviderError as VoxtralTTSError

try:
    from roomkit_providers.tts.voxtral import (
        VoxtralTTSConfig,
        VoxtralTTSProvider,
    )
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.tts",
        "roomkit_providers.tts.voxtral",
    }:
        raise
    raise ImportError(
        "voxtral requires roomkit-providers>=0.13.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.13.0'."
    ) from exc

__all__ = ["VoxtralTTSError", "VoxtralTTSConfig", "VoxtralTTSProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "VoxtralTTSError": "roomkit.providers.ai.ProviderError",
        "VoxtralTTSConfig": "roomkit_providers.tts.voxtral.VoxtralTTSConfig",
        "VoxtralTTSProvider": "roomkit_providers.tts.voxtral.VoxtralTTSProvider",
    },
)
