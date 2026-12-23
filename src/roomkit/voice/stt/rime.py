"""Compatibility imports for native Rime speech recognition."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.stt import STTError as RimeSTTError
    from roomkit_providers.stt.rime import (
        RimeSTTConfig,
        RimeSTTProvider,
    )
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.stt",
        "roomkit_providers.stt.rime",
    }:
        raise
    raise ImportError(
        "Rime speech recognition requires roomkit-providers>=0.12.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.12.0'."
    ) from exc

__all__ = ["RimeSTTConfig", "RimeSTTError", "RimeSTTProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "RimeSTTConfig": "roomkit_providers.stt.rime.RimeSTTConfig",
        "RimeSTTProvider": "roomkit_providers.stt.rime.RimeSTTProvider",
        "RimeSTTError": "roomkit_providers.stt.STTError",
    },
)
