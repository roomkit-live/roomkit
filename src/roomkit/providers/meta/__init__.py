"""Meta Model API providers — Muse Spark, Wonder and Ember (chat), and Muse Image.

Muse Voice Transcribe is available from :mod:`roomkit_providers.stt.meta`.
"""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

if TYPE_CHECKING:
    from roomkit.providers.meta.ai import MetaAIProvider
    from roomkit.providers.meta.config import MetaConfig, MetaImageConfig
    from roomkit.providers.meta.image import MetaImageProvider
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "MetaAIProvider": "roomkit.providers.meta.ai",
            "MetaConfig": "roomkit.providers.meta.config",
            "MetaImageConfig": "roomkit.providers.meta.config",
            "MetaImageProvider": "roomkit.providers.meta.image",
        },
    )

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
