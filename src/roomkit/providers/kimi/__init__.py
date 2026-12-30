"""Kimi provider: OpenAI-compatible chat that reads its reasoning back."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

if TYPE_CHECKING:
    from roomkit.providers.kimi.ai import KimiAIProvider
    from roomkit.providers.kimi.config import KimiConfig
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "KimiAIProvider": "roomkit.providers.kimi.ai",
            "KimiConfig": "roomkit.providers.kimi.config",
        },
    )

__all__ = ["KimiAIProvider", "KimiConfig"]

_deprecate_provider_exports(
    globals(),
    {
        "KimiAIProvider": "roomkit_providers.llm.kimi.Kimi",
        "KimiConfig": "roomkit_providers.llm.kimi.KimiConfig",
    },
)
