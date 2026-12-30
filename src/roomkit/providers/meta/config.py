"""Compatibility exports for roomkit-providers."""

from roomkit._provider_migration import require_vendor_package

with require_vendor_package():
    from roomkit_providers.image.meta import MetaImageConfig as MetaImageConfig
    from roomkit_providers.llm.meta import MetaConfig as MetaConfig
