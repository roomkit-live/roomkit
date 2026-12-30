"""OpenRouter provider — OpenAI-compatible access to 300+ models behind one key."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

if TYPE_CHECKING:
    from roomkit.providers.openrouter.ai import OpenRouterAIProvider
    from roomkit.providers.openrouter.config import OpenRouterConfig, OpenRouterImageConfig
    from roomkit.providers.openrouter.image import OpenRouterImageProvider
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "OpenRouterAIProvider": "roomkit.providers.openrouter.ai",
            "OpenRouterConfig": "roomkit.providers.openrouter.config",
            "OpenRouterImageConfig": "roomkit.providers.openrouter.config",
            "OpenRouterImageProvider": "roomkit.providers.openrouter.image",
        },
    )

__all__ = [
    "OpenRouterAIProvider",
    "OpenRouterConfig",
    "OpenRouterImageConfig",
    "OpenRouterImageProvider",
]

_deprecate_provider_exports(
    globals(),
    {
        "OpenRouterAIProvider": "roomkit_providers.llm.openrouter.OpenRouter",
        "OpenRouterConfig": "roomkit_providers.llm.openrouter.OpenRouterConfig",
        "OpenRouterImageConfig": "roomkit_providers.image.openrouter.OpenRouterImageConfig",
        "OpenRouterImageProvider": "roomkit_providers.image.openrouter.OpenRouterImage",
    },
)
