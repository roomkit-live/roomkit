"""Compatibility imports for rime speech synthesis."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.ai import ProviderError as RimeTTSError

try:
    from roomkit_providers.tts.rime import (
        RimeTTSConfig,
        RimeTTSProvider,
    )
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.tts",
        "roomkit_providers.tts.rime",
    }:
        raise
    raise ImportError(
        "rime requires roomkit-providers>=0.13.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.13.0'."
    ) from exc

__all__ = ["RimeTTSError", "RimeTTSConfig", "RimeTTSProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "RimeTTSError": "roomkit.providers.ai.ProviderError",
        "RimeTTSConfig": "roomkit_providers.tts.rime.RimeTTSConfig",
        "RimeTTSProvider": "roomkit_providers.tts.rime.RimeTTSProvider",
    },
)
