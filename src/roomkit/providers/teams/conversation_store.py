"""Compatibility exports for roomkit-providers."""

from roomkit._provider_migration import require_vendor_package

with require_vendor_package(minimum="0.33.0"):
    from roomkit_providers.teams import ConversationReferenceStore as ConversationReferenceStore
    from roomkit_providers.teams import (
        InMemoryConversationReferenceStore as InMemoryConversationReferenceStore,
    )
