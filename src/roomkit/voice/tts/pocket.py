"""Compatibility imports for pocket speech synthesis."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.tts.pocket import (
        PocketTTSConfig,
        PocketTTSProvider,
    )
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.tts",
        "roomkit_providers.tts.pocket",
    }:
        raise
    raise ImportError(
        "pocket requires roomkit-providers>=0.13.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.13.0'."
    ) from exc

__all__ = ["PocketTTSConfig", "PocketTTSProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "PocketTTSConfig": "roomkit_providers.tts.pocket.PocketTTSConfig",
        "PocketTTSProvider": "roomkit_providers.tts.pocket.PocketTTSProvider",
    },
)
