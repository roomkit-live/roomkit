"""Compatibility exports for roomkit-providers."""

from roomkit._provider_migration import require_vendor_package

with require_vendor_package():
    from roomkit_providers.image.openrouter import OpenRouterImageConfig as OpenRouterImageConfig
    from roomkit_providers.llm.openrouter import OpenRouterConfig as OpenRouterConfig
