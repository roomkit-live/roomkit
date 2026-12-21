"""Cerebras chat through roomkit-providers."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.cerebras.ai import CerebrasAIProvider
from roomkit.providers.cerebras.config import CerebrasConfig

__all__ = ["CerebrasAIProvider", "CerebrasConfig"]

_deprecate_provider_exports(
    globals(),
    {
        "CerebrasAIProvider": "roomkit_providers.llm.cerebras.Cerebras",
        "CerebrasConfig": "roomkit_providers.llm.cerebras.CerebrasConfig",
    },
)
