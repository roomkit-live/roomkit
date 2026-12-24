"""Compatibility imports for gradium speech synthesis."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.tts.gradium import (
        GradiumDialogueEvent,
        GradiumTTSConfig,
        GradiumTTSProvider,
    )
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.tts",
        "roomkit_providers.tts.gradium",
    }:
        raise
    raise ImportError(
        "gradium requires roomkit-providers>=0.13.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.13.0'."
    ) from exc

__all__ = ["GradiumTTSConfig", "GradiumTTSProvider", "GradiumDialogueEvent"]

_deprecate_provider_exports(
    globals(),
    {
        "GradiumTTSConfig": "roomkit_providers.tts.gradium.GradiumTTSConfig",
        "GradiumTTSProvider": "roomkit_providers.tts.gradium.GradiumTTSProvider",
        "GradiumDialogueEvent": "roomkit_providers.tts.gradium.GradiumDialogueEvent",
    },
)
