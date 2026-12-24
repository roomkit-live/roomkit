"""Compatibility imports for fish_audio speech synthesis."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.ai import ProviderError as FishAudioTTSError

try:
    from roomkit_providers.tts.fish_audio import (
        LATENCIES,
        MAX_DIALOGUE_SPEAKERS,
        MODELS,
        SAMPLE_RATES,
        FishAudioTTSConfig,
        FishAudioTTSProvider,
    )
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.tts",
        "roomkit_providers.tts.fish_audio",
    }:
        raise
    raise ImportError(
        "fish_audio requires roomkit-providers>=0.13.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.13.0'."
    ) from exc

__all__ = [
    "MAX_DIALOGUE_SPEAKERS",
    "SAMPLE_RATES",
    "LATENCIES",
    "MODELS",
    "FishAudioTTSError",
    "FishAudioTTSConfig",
    "FishAudioTTSProvider",
]

_deprecate_provider_exports(
    globals(),
    {
        "MAX_DIALOGUE_SPEAKERS": "roomkit_providers.tts.fish_audio.MAX_DIALOGUE_SPEAKERS",
        "SAMPLE_RATES": "roomkit_providers.tts.fish_audio.SAMPLE_RATES",
        "LATENCIES": "roomkit_providers.tts.fish_audio.LATENCIES",
        "MODELS": "roomkit_providers.tts.fish_audio.MODELS",
        "FishAudioTTSError": "roomkit.providers.ai.ProviderError",
        "FishAudioTTSConfig": "roomkit_providers.tts.fish_audio.FishAudioTTSConfig",
        "FishAudioTTSProvider": "roomkit_providers.tts.fish_audio.FishAudioTTSProvider",
    },
)
