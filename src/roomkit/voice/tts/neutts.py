"""Compatibility imports for neutts speech synthesis."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.tts.neutts import (
        NeuTTSConfig,
        NeuTTSProvider,
    )
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.tts",
        "roomkit_providers.tts.neutts",
    }:
        raise
    raise ImportError(
        "neutts requires roomkit-providers>=0.13.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.13.0'."
    ) from exc

if NeuTTSConfig.model_config.get("extra") != "forbid":
    raise ImportError(
        "NeuTTS Mini requires roomkit-providers>=0.13.0 to reject obsolete Nano/Air options."
    )

__all__ = ["NeuTTSConfig", "NeuTTSProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "NeuTTSConfig": "roomkit_providers.tts.neutts.NeuTTSConfig",
        "NeuTTSProvider": "roomkit_providers.tts.neutts.NeuTTSProvider",
    },
)
