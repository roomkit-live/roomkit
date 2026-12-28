"""Compatibility imports for anam."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_realtime_client as _require_realtime_client

with _require_realtime_client("0.23.0"):
    from roomkit_providers.anam.avatar import AnamAvatarProvider

__all__ = ["AnamAvatarProvider"]

_deprecate_provider_exports(
    globals(),
    {name: f"roomkit_providers.anam.{name}" for name in __all__},
)
