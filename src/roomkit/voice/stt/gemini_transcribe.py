"""Compatibility imports for native Gemini speech recognition."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.stt.gemini import (
        GeminiTranscribeConfig,
        GeminiTranscribeProvider,
    )
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.stt",
        "roomkit_providers.stt.gemini",
    }:
        raise
    raise ImportError(
        "Gemini speech recognition requires roomkit-providers>=0.12.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.12.0'."
    ) from exc

__all__ = ["GeminiTranscribeConfig", "GeminiTranscribeProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "GeminiTranscribeConfig": "roomkit_providers.stt.gemini.GeminiTranscribeConfig",
        "GeminiTranscribeProvider": "roomkit_providers.stt.gemini.GeminiTranscribeProvider",
    },
)
