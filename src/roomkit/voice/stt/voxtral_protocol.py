"""Compatibility imports for native Voxtral speech recognition."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.stt import STTError as VoxtralSTTError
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

__all__ = ["VoxtralSTTError"]

_deprecate_provider_exports(
    globals(),
    {
        "VoxtralSTTError": "roomkit_providers.stt.STTError",
    },
)
