"""Meta Model API providers — Muse Spark, Wonder and Ember (chat), and Muse Image.

The speech-to-text model (Muse Voice Transcribe) lives beside the STT ABC, in
:mod:`roomkit.voice.stt.meta`: an implementation sits with the contract it
implements, not with its vendor.
"""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.meta.ai import MetaAIProvider
from roomkit.providers.meta.config import MetaConfig, MetaImageConfig
from roomkit.providers.meta.image import MetaImageProvider

__all__ = [
    "MetaAIProvider",
    "MetaConfig",
    "MetaImageConfig",
    "MetaImageProvider",
]

_deprecate_provider_exports(
    globals(),
    {
        "MetaAIProvider": "roomkit_providers.llm.meta.Meta",
        "MetaConfig": "roomkit_providers.llm.meta.MetaConfig",
        "MetaImageConfig": "roomkit_providers.image.meta.MetaImageConfig",
        "MetaImageProvider": "roomkit_providers.image.meta.MetaImage",
    },
)
