"""Compatibility imports for realtime.personaplex."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

if TYPE_CHECKING:
    from roomkit.providers.personaplex.config import PersonaPlexConfig
    from roomkit.providers.personaplex.realtime import PersonaPlexRealtimeProvider
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "PersonaPlexConfig": "roomkit.providers.personaplex.config",
            "PersonaPlexRealtimeProvider": "roomkit.providers.personaplex.realtime",
        },
    )

__all__ = ["PersonaPlexConfig", "PersonaPlexRealtimeProvider"]
_deprecate_provider_exports(
    globals(),
    {name: f"roomkit_providers.realtime.personaplex.{name}" for name in __all__},
)
