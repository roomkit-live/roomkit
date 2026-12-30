"""DeepSeek provider — OpenAI-compatible chat with DeepSeek's thinking mode."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

if TYPE_CHECKING:
    from roomkit.providers.deepseek.ai import DeepSeekAIProvider
    from roomkit.providers.deepseek.config import DeepSeekConfig
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "DeepSeekAIProvider": "roomkit.providers.deepseek.ai",
            "DeepSeekConfig": "roomkit.providers.deepseek.config",
        },
    )

__all__ = ["DeepSeekAIProvider", "DeepSeekConfig"]

_deprecate_provider_exports(
    globals(),
    {
        "DeepSeekAIProvider": "roomkit_providers.llm.deepseek.DeepSeek",
        "DeepSeekConfig": "roomkit_providers.llm.deepseek.DeepSeekConfig",
    },
)
