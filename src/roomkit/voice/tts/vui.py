"""Compatibility imports for vui speech synthesis."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.tts.vui import (
        VUI_TAGS,
        VuiTTSConfig,
        VuiTTSProvider,
        VuiVoice,
    )
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.tts",
        "roomkit_providers.tts.vui",
    }:
        raise
    raise ImportError(
        "vui requires roomkit-providers>=0.13.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.13.0'."
    ) from exc

__all__ = ["VUI_TAGS", "VuiTTSConfig", "VuiTTSProvider", "VuiVoice"]

_deprecate_provider_exports(
    globals(),
    {
        "VUI_TAGS": "roomkit_providers.tts.vui.VUI_TAGS",
        "VuiTTSConfig": "roomkit_providers.tts.vui.VuiTTSConfig",
        "VuiTTSProvider": "roomkit_providers.tts.vui.VuiTTSProvider",
        "VuiVoice": "roomkit_providers.tts.vui.VuiVoice",
    },
)
