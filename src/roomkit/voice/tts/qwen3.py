"""Compatibility imports for qwen3 speech synthesis."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.tts.qwen3 import (
        Qwen3TTSConfig,
        Qwen3TTSProvider,
        VoiceCloneConfig,
    )
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.tts",
        "roomkit_providers.tts.qwen3",
    }:
        raise
    raise ImportError(
        "qwen3 requires roomkit-providers>=0.13.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.13.0'."
    ) from exc

__all__ = ["Qwen3TTSConfig", "Qwen3TTSProvider", "VoiceCloneConfig"]

_deprecate_provider_exports(
    globals(),
    {
        "Qwen3TTSConfig": "roomkit_providers.tts.qwen3.Qwen3TTSConfig",
        "Qwen3TTSProvider": "roomkit_providers.tts.qwen3.Qwen3TTSProvider",
        "VoiceCloneConfig": "roomkit_providers.tts.qwen3.VoiceCloneConfig",
    },
)
