"""Kimi provider: OpenAI-compatible chat that reads its reasoning back."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.kimi.ai import KimiAIProvider
from roomkit.providers.kimi.config import KimiConfig

__all__ = ["KimiAIProvider", "KimiConfig"]

_deprecate_provider_exports(
    globals(),
    {
        "KimiAIProvider": "roomkit_providers.llm.kimi.Kimi",
        "KimiConfig": "roomkit_providers.llm.kimi.KimiConfig",
    },
)
