"""Compatibility imports for Azure Speech synthesis."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.ai import ProviderError as AzureSpeechTTSError

try:
    from roomkit_providers.tts.azure_speech import (
        AzureSpeechTTSConfig,
        AzureSpeechTTSProvider,
    )
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.tts",
        "roomkit_providers.tts.azure_speech",
    }:
        raise
    raise ImportError(
        "azure_speech requires roomkit-providers>=0.13.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.13.0'."
    ) from exc

__all__ = ["AzureSpeechTTSError", "AzureSpeechTTSConfig", "AzureSpeechTTSProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "AzureSpeechTTSError": "roomkit.providers.ai.ProviderError",
        "AzureSpeechTTSConfig": "roomkit_providers.tts.azure_speech.AzureSpeechTTSConfig",
        "AzureSpeechTTSProvider": "roomkit_providers.tts.azure_speech.AzureSpeechTTSProvider",
    },
)
