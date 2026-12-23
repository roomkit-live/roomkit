"""Compatibility imports for native Gradium speech recognition."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.stt.gradium import GradiumSTTConfig, GradiumSTTProvider
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.stt",
        "roomkit_providers.stt.gradium",
    }:
        raise
    raise ImportError(
        "Gradium speech recognition requires roomkit-providers>=0.10.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.10.0'."
    ) from exc

__all__ = ["GradiumSTTConfig", "GradiumSTTProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "GradiumSTTConfig": "roomkit_providers.stt.gradium.GradiumSTTConfig",
        "GradiumSTTProvider": "roomkit_providers.stt.gradium.GradiumSTTProvider",
    },
)
