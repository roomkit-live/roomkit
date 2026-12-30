"""Compatibility exports for roomkit-providers."""

from roomkit._provider_migration import require_vendor_package

with require_vendor_package():
    from roomkit_providers.buzz.agent import BuzzAgent as BuzzAgent
    from roomkit_providers.buzz.agent import BuzzAgentStopCause as BuzzAgentStopCause
