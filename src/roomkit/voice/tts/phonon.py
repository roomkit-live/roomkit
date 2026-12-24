"""Compatibility imports for native PhononTTS speech synthesis."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.tts.phonon import PhononTTSConfig, PhononTTSProvider
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.tts",
        "roomkit_providers.tts.phonon",
    }:
        raise
    raise ImportError(
        "PhononTTS requires roomkit-providers>=0.12.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.12.0'."
    ) from exc

__all__ = ["PhononTTSConfig", "PhononTTSProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "PhononTTSConfig": "roomkit_providers.tts.phonon.PhononTTSConfig",
        "PhononTTSProvider": "roomkit_providers.tts.phonon.PhononTTSProvider",
    },
)
