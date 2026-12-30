"""Cerebras chat through roomkit-providers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

if TYPE_CHECKING:
    from roomkit.providers.cerebras.ai import CerebrasAIProvider
    from roomkit.providers.cerebras.config import CerebrasConfig
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "CerebrasAIProvider": "roomkit.providers.cerebras.ai",
            "CerebrasConfig": "roomkit.providers.cerebras.config",
        },
    )

__all__ = ["CerebrasAIProvider", "CerebrasConfig"]

_deprecate_provider_exports(
    globals(),
    {
        "CerebrasAIProvider": "roomkit_providers.llm.cerebras.Cerebras",
        "CerebrasConfig": "roomkit_providers.llm.cerebras.CerebrasConfig",
    },
)
