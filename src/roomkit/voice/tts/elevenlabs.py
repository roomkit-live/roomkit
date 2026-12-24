"""Compatibility imports for elevenlabs speech synthesis."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.tts.elevenlabs import (
        EXPRESSIVE_TAGS,
        MODEL_FLASH_V2_5,
        MODEL_MULTILINGUAL_V2,
        MODEL_TURBO_V2_5,
        MODEL_V3,
        MODEL_V4,
        MODEL_V4_TURBO,
        ElevenLabsConfig,
        ElevenLabsTTSProvider,
    )
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.tts",
        "roomkit_providers.tts.elevenlabs",
    }:
        raise
    raise ImportError(
        "elevenlabs requires roomkit-providers>=0.13.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.13.0'."
    ) from exc

__all__ = [
    "MODEL_MULTILINGUAL_V2",
    "MODEL_TURBO_V2_5",
    "MODEL_FLASH_V2_5",
    "MODEL_V3",
    "MODEL_V4",
    "MODEL_V4_TURBO",
    "EXPRESSIVE_TAGS",
    "ElevenLabsConfig",
    "ElevenLabsTTSProvider",
]

_deprecate_provider_exports(
    globals(),
    {
        "MODEL_MULTILINGUAL_V2": "roomkit_providers.tts.elevenlabs.MODEL_MULTILINGUAL_V2",
        "MODEL_TURBO_V2_5": "roomkit_providers.tts.elevenlabs.MODEL_TURBO_V2_5",
        "MODEL_FLASH_V2_5": "roomkit_providers.tts.elevenlabs.MODEL_FLASH_V2_5",
        "MODEL_V3": "roomkit_providers.tts.elevenlabs.MODEL_V3",
        "MODEL_V4": "roomkit_providers.tts.elevenlabs.MODEL_V4",
        "MODEL_V4_TURBO": "roomkit_providers.tts.elevenlabs.MODEL_V4_TURBO",
        "EXPRESSIVE_TAGS": "roomkit_providers.tts.elevenlabs.EXPRESSIVE_TAGS",
        "ElevenLabsConfig": "roomkit_providers.tts.elevenlabs.ElevenLabsConfig",
        "ElevenLabsTTSProvider": "roomkit_providers.tts.elevenlabs.ElevenLabsTTSProvider",
    },
)
