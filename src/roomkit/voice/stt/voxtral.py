"""Compatibility imports for native Voxtral speech recognition."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.stt import STTError as VoxtralSTTError
    from roomkit_providers.stt.voxtral import (
        VoxtralSTTConfig,
        VoxtralSTTProvider,
        VoxtralTurnDetection,
    )
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.stt",
        "roomkit_providers.stt.voxtral",
    }:
        raise
    raise ImportError(
        "Voxtral speech recognition requires roomkit-providers>=0.12.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.12.0'."
    ) from exc

__all__ = ["VoxtralSTTConfig", "VoxtralSTTError", "VoxtralSTTProvider", "VoxtralTurnDetection"]

_deprecate_provider_exports(
    globals(),
    {
        "VoxtralSTTConfig": "roomkit_providers.stt.voxtral.VoxtralSTTConfig",
        "VoxtralSTTProvider": "roomkit_providers.stt.voxtral.VoxtralSTTProvider",
        "VoxtralTurnDetection": "roomkit_providers.stt.voxtral.VoxtralTurnDetection",
        "VoxtralSTTError": "roomkit_providers.stt.STTError",
    },
)
