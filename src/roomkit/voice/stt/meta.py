"""Compatibility imports for Meta Muse Voice Transcribe."""

from __future__ import annotations

from typing import Literal

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.stt import STTError as MetaSTTError
    from roomkit_providers.stt.meta import MetaSttConfig as MetaSTTConfig
    from roomkit_providers.stt.meta import MetaSttProvider as MetaSTTProvider
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.stt",
        "roomkit_providers.stt.meta",
    }:
        raise
    raise ImportError(
        "Meta speech recognition requires roomkit-providers>=0.8.0. "
        "Run python -m pip install 'roomkit-providers>=0.8.0'."
    ) from exc

DEFAULT_MODEL: str = MetaSTTConfig.model_fields["model"].default
SUPPORTED_LANGUAGES = MetaSTTConfig.supported_languages()
MetaSTTMode = Literal["ENDPOINTING", "PUSH_TO_TALK", "DIARIZATION"]

__all__ = [
    "DEFAULT_MODEL",
    "SUPPORTED_LANGUAGES",
    "MetaSTTConfig",
    "MetaSTTError",
    "MetaSTTMode",
    "MetaSTTProvider",
]

_deprecate_provider_exports(
    globals(),
    {
        "MetaSTTConfig": "roomkit_providers.stt.meta.MetaSttConfig",
        "MetaSTTError": "roomkit_providers.stt.STTError",
        "MetaSTTProvider": "roomkit_providers.stt.meta.MetaSttProvider",
    },
)
