"""MiniMax provider: OpenAI-compatible chat that reads its reasoning back."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.minimax.ai import MiniMaxAIProvider
from roomkit.providers.minimax.config import MiniMaxConfig

__all__ = ["MiniMaxAIProvider", "MiniMaxConfig"]

_deprecate_provider_exports(
    globals(),
    {
        "MiniMaxAIProvider": "roomkit_providers.llm.minimax.MiniMax",
        "MiniMaxConfig": "roomkit_providers.llm.minimax.MiniMaxConfig",
    },
)
