"""Google Gemini provider."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

if TYPE_CHECKING:
    from roomkit.providers.gemini.ai import GeminiAIProvider
    from roomkit.providers.gemini.config import GeminiConfig, GeminiImageConfig
    from roomkit.providers.gemini.image import GeminiImageProvider
    from roomkit.providers.gemini.realtime import GeminiLiveProvider
    from roomkit.providers.gemini.vertex import GeminiVertexConfig, GeminiVertexProvider
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "GeminiAIProvider": "roomkit.providers.gemini.ai",
            "GeminiConfig": "roomkit.providers.gemini.config",
            "GeminiImageConfig": "roomkit.providers.gemini.config",
            "GeminiImageProvider": "roomkit.providers.gemini.image",
            "GeminiLiveProvider": "roomkit.providers.gemini.realtime",
            "GeminiVertexConfig": "roomkit.providers.gemini.vertex",
            "GeminiVertexProvider": "roomkit.providers.gemini.vertex",
        },
    )


__all__ = [
    "GeminiAIProvider",
    "GeminiConfig",
    "GeminiImageConfig",
    "GeminiImageProvider",
    "GeminiLiveProvider",
    "GeminiVertexConfig",
    "GeminiVertexProvider",
]

_deprecate_provider_exports(
    globals(),
    {
        "GeminiLiveProvider": "roomkit_providers.realtime.gemini.GeminiLiveProvider",
        "GeminiAIProvider": "roomkit_providers.llm.gemini.Gemini",
        "GeminiConfig": "roomkit_providers.llm.gemini.GeminiConfig",
        "GeminiImageConfig": "roomkit_providers.image.gemini.GeminiImageConfig",
        "GeminiImageProvider": "roomkit_providers.image.gemini.GeminiImage",
        "GeminiVertexConfig": "roomkit_providers.llm.vertex.GeminiVertexConfig",
        "GeminiVertexProvider": "roomkit_providers.llm.vertex.GeminiVertex",
    },
)
