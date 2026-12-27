"""Compatibility imports for the original realtime constructor."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_realtime_client as _require_realtime_client

with _require_realtime_client():
    from roomkit_providers.realtime._compat.openai.live_policy import (
        LiveDelegationPolicy,
    )

__all__ = ["LiveDelegationPolicy"]

_deprecate_provider_exports(
    globals(),
    {"LiveDelegationPolicy": "roomkit_providers.realtime.openai_live.LiveDelegationPolicy"},
)
