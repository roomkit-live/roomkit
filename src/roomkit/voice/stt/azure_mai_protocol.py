"""Compatibility imports for native AzureMAI speech recognition."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.stt import STTError as AzureMAISTTError
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.stt",
        "roomkit_providers.stt.azure_mai",
    }:
        raise
    raise ImportError(
        "AzureMAI speech recognition requires roomkit-providers>=0.12.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.12.0'."
    ) from exc

__all__ = ["AzureMAISTTError"]

_deprecate_provider_exports(
    globals(),
    {
        "AzureMAISTTError": "roomkit_providers.stt.STTError",
    },
)
