"""Compatibility imports for anam."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

if TYPE_CHECKING:
    from roomkit.providers.anam.avatar import AnamAvatarProvider
    from roomkit.providers.anam.config import AnamConfig
    from roomkit.providers.anam.realtime import AnamRealtimeProvider
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "AnamConfig": "roomkit.providers.anam.config",
            "AnamAvatarProvider": "roomkit.providers.anam.avatar",
            "AnamRealtimeProvider": "roomkit.providers.anam.realtime",
        },
    )

__all__ = ["AnamConfig", "AnamAvatarProvider", "AnamRealtimeProvider"]
_deprecate_provider_exports(
    globals(),
    {name: f"roomkit_providers.anam.{name}" for name in __all__},
)
