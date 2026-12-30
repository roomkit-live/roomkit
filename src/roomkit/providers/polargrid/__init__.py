"""PolarGrid chat with regional routing through roomkit-providers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

if TYPE_CHECKING:
    from roomkit.providers.polargrid.ai import PolarGridAIProvider
    from roomkit.providers.polargrid.config import PolarGridConfig
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "PolarGridAIProvider": "roomkit.providers.polargrid.ai",
            "PolarGridConfig": "roomkit.providers.polargrid.config",
        },
    )
from roomkit.providers.polargrid.models import PolarGridRegion

__all__ = ["PolarGridAIProvider", "PolarGridConfig", "PolarGridRegion"]

_deprecate_provider_exports(
    globals(),
    {
        "PolarGridAIProvider": "roomkit_providers.llm.polargrid.PolarGrid",
        "PolarGridConfig": "roomkit_providers.llm.polargrid.PolarGridConfig",
    },
)
