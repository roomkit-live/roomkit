"""Compatibility imports for fluxions speech synthesis."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.tts.fluxions import (
        FluxionsTTSConfig,
        FluxionsTTSProvider,
    )
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.tts",
        "roomkit_providers.tts.fluxions",
    }:
        raise
    raise ImportError(
        "fluxions requires roomkit-providers>=0.13.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.13.0'."
    ) from exc

__all__ = ["FluxionsTTSConfig", "FluxionsTTSProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "FluxionsTTSConfig": "roomkit_providers.tts.fluxions.FluxionsTTSConfig",
        "FluxionsTTSProvider": "roomkit_providers.tts.fluxions.FluxionsTTSProvider",
    },
)
