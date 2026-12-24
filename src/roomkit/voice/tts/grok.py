"""Compatibility imports for grok speech synthesis."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.tts.grok import (
        GROK_VOICES,
        GrokTTSConfig,
        GrokTTSProvider,
    )
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.tts",
        "roomkit_providers.tts.grok",
    }:
        raise
    raise ImportError(
        "grok requires roomkit-providers>=0.13.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.13.0'."
    ) from exc

__all__ = ["GROK_VOICES", "GrokTTSConfig", "GrokTTSProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "GROK_VOICES": "roomkit_providers.tts.grok.GROK_VOICES",
        "GrokTTSConfig": "roomkit_providers.tts.grok.GrokTTSConfig",
        "GrokTTSProvider": "roomkit_providers.tts.grok.GrokTTSProvider",
    },
)
