"""PolarGrid chat with regional routing through roomkit-providers."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.polargrid.ai import PolarGridAIProvider
from roomkit.providers.polargrid.config import PolarGridConfig
from roomkit.providers.polargrid.models import PolarGridRegion

__all__ = ["PolarGridAIProvider", "PolarGridConfig", "PolarGridRegion"]

_deprecate_provider_exports(
    globals(),
    {
        "PolarGridAIProvider": "roomkit_providers.llm.polargrid.PolarGrid",
        "PolarGridConfig": "roomkit_providers.llm.polargrid.PolarGridConfig",
    },
)
