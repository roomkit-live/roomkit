"""Azure AI Studio provider."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.azure.ai import AzureAIProvider
from roomkit.providers.azure.config import AzureAIConfig, AzureImageConfig
from roomkit.providers.azure.image import AzureImageProvider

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
