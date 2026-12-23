"""Compatibility imports for the native Deepgram speech recognizer."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

_REQUIRED = (
    "Deepgram speech recognition requires roomkit-providers>=0.9.0. "
    "Run python -m pip install --upgrade 'roomkit-providers>=0.9.0'."
)

try:
    from roomkit_providers.stt.deepgram import DeepgramSTTConfig as DeepgramConfig
    from roomkit_providers.stt.deepgram import DeepgramSTTProvider
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.stt",
        "roomkit_providers.stt.deepgram",
    }:
        raise
    raise ImportError(_REQUIRED) from exc

# Earlier wheels accepted but silently discarded Nova speaker settings.
if "diarize_model" not in DeepgramConfig.model_fields:
    raise ImportError(_REQUIRED)

__all__ = ["DeepgramConfig", "DeepgramSTTProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "DeepgramConfig": "roomkit_providers.stt.deepgram.DeepgramSTTConfig",
        "DeepgramSTTProvider": "roomkit_providers.stt.deepgram.DeepgramSTTProvider",
    },
)
