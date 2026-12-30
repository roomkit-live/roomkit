"""Compatibility exports for roomkit-providers."""

from roomkit._provider_migration import require_vendor_package

with require_vendor_package():
    from roomkit_providers.image.azure import AzureImageConfig as AzureImageConfig
    from roomkit_providers.llm.azure import AzureAIConfig as AzureAIConfig
