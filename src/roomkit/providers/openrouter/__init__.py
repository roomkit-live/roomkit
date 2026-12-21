"""OpenRouter provider — OpenAI-compatible access to 300+ models behind one key."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.openrouter.ai import OpenRouterAIProvider
from roomkit.providers.openrouter.config import OpenRouterConfig, OpenRouterImageConfig
from roomkit.providers.openrouter.image import OpenRouterImageProvider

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
