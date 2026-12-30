"""Native chat client for a LiteLLM proxy. The gateway owns keys, routing and budgets."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

if TYPE_CHECKING:
    from roomkit.providers.litellm.ai import LiteLLMAIProvider
    from roomkit.providers.litellm.config import LiteLLMConfig
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "LiteLLMAIProvider": "roomkit.providers.litellm.ai",
            "LiteLLMConfig": "roomkit.providers.litellm.config",
        },
    )

__all__ = ["LiteLLMAIProvider", "LiteLLMConfig"]

_deprecate_provider_exports(
    globals(),
    {
        "LiteLLMAIProvider": "roomkit_providers.llm.litellm.LiteLLM",
        "LiteLLMConfig": "roomkit_providers.llm.litellm.LiteLLMConfig",
    },
)
