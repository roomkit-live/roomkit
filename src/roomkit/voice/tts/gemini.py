"""Compatibility imports for gemini speech synthesis."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.tts.gemini import (
        GEMINI_TTS_MODELS,
        OUTPUT_SAMPLE_RATE,
        GeminiTTSConfig,
        GeminiTTSProvider,
    )
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.tts",
        "roomkit_providers.tts.gemini",
    }:
        raise
    raise ImportError(
        "gemini requires roomkit-providers>=0.13.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.13.0'."
    ) from exc

__all__ = ["OUTPUT_SAMPLE_RATE", "GEMINI_TTS_MODELS", "GeminiTTSConfig", "GeminiTTSProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "OUTPUT_SAMPLE_RATE": "roomkit_providers.tts.gemini.OUTPUT_SAMPLE_RATE",
        "GEMINI_TTS_MODELS": "roomkit_providers.tts.gemini.GEMINI_TTS_MODELS",
        "GeminiTTSConfig": "roomkit_providers.tts.gemini.GeminiTTSConfig",
        "GeminiTTSProvider": "roomkit_providers.tts.gemini.GeminiTTSProvider",
    },
)
