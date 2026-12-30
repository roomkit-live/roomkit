"""Compatibility exports for roomkit-providers."""

from roomkit._provider_migration import require_vendor_package

with require_vendor_package():
    from roomkit_providers.image.gemini import GeminiImageConfig as GeminiImageConfig
    from roomkit_providers.llm.gemini import GeminiConfig as GeminiConfig
