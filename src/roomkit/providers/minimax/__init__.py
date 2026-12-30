"""MiniMax provider: OpenAI-compatible chat that reads its reasoning back."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

if TYPE_CHECKING:
    from roomkit.providers.minimax.ai import MiniMaxAIProvider
    from roomkit.providers.minimax.config import MiniMaxConfig
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "MiniMaxAIProvider": "roomkit.providers.minimax.ai",
            "MiniMaxConfig": "roomkit.providers.minimax.config",
        },
    )

__all__ = ["MiniMaxAIProvider", "MiniMaxConfig"]

_deprecate_provider_exports(
    globals(),
    {
        "MiniMaxAIProvider": "roomkit_providers.llm.minimax.MiniMax",
        "MiniMaxConfig": "roomkit_providers.llm.minimax.MiniMaxConfig",
    },
)
