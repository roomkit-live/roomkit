"""Compatibility exports for roomkit-providers."""

from roomkit._provider_migration import require_vendor_package

with require_vendor_package():
    from roomkit_providers.telegram.botapi import entity_text as entity_text
    from roomkit_providers.telegram.botapi import mentions_bot as mentions_bot
