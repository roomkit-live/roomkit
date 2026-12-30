"""Azure AI Studio provider."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

if TYPE_CHECKING:
    from roomkit.providers.azure.ai import AzureAIProvider
    from roomkit.providers.azure.config import AzureAIConfig, AzureImageConfig
    from roomkit.providers.azure.image import AzureImageProvider
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "AzureAIConfig": "roomkit.providers.azure.config",
            "AzureAIProvider": "roomkit.providers.azure.ai",
            "AzureImageConfig": "roomkit.providers.azure.config",
            "AzureImageProvider": "roomkit.providers.azure.image",
        },
    )

__all__ = ["AzureAIConfig", "AzureAIProvider", "AzureImageConfig", "AzureImageProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "AzureAIConfig": "roomkit_providers.llm.azure.AzureAIConfig",
        "AzureAIProvider": "roomkit_providers.llm.azure.AzureAI",
        "AzureImageConfig": "roomkit_providers.image.azure.AzureImageConfig",
        "AzureImageProvider": "roomkit_providers.image.azure.AzureImage",
    },
)
