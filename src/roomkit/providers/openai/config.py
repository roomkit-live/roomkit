"""Compatibility exports for roomkit-providers."""

from roomkit._provider_migration import require_vendor_package

with require_vendor_package():
    from roomkit_providers.image.openai import OpenAIImageConfig as OpenAIImageConfig
    from roomkit_providers.llm.openai import OpenAIConfig as OpenAIConfig
