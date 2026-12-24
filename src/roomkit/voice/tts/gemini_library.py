"""Compatibility imports for gemini_library speech synthesis."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.tts.gemini_library import (
        CONSENT_STATEMENTS,
        REPLICATION_SAMPLE_RATE,
        GeminiVoiceLibrary,
        GeminiVoiceLibraryConfig,
    )
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.tts",
        "roomkit_providers.tts.gemini_library",
    }:
        raise
    raise ImportError(
        "gemini_library requires roomkit-providers>=0.13.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.13.0'."
    ) from exc

__all__ = [
    "REPLICATION_SAMPLE_RATE",
    "GeminiVoiceLibraryConfig",
    "GeminiVoiceLibrary",
    "CONSENT_STATEMENTS",
]

_deprecate_provider_exports(
    globals(),
    {
        "REPLICATION_SAMPLE_RATE": "roomkit_providers.tts.gemini_library.REPLICATION_SAMPLE_RATE",
        "GeminiVoiceLibraryConfig": (
            "roomkit_providers.tts.gemini_library.GeminiVoiceLibraryConfig"
        ),
        "GeminiVoiceLibrary": "roomkit_providers.tts.gemini_library.GeminiVoiceLibrary",
        "CONSENT_STATEMENTS": "roomkit_providers.tts.gemini_library.CONSENT_STATEMENTS",
    },
)
