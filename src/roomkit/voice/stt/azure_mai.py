"""Compatibility imports for native AzureMAI speech recognition."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.stt import STTError as AzureMAISTTError
    from roomkit_providers.stt.azure_mai import (
        AzureMAISTTConfig,
        AzureMAISTTProvider,
    )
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

__all__ = ["AzureMAISTTConfig", "AzureMAISTTError", "AzureMAISTTProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "AzureMAISTTConfig": "roomkit_providers.stt.azure_mai.AzureMAISTTConfig",
        "AzureMAISTTProvider": "roomkit_providers.stt.azure_mai.AzureMAISTTProvider",
        "AzureMAISTTError": "roomkit_providers.stt.STTError",
    },
)
