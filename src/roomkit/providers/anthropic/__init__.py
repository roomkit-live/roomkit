"""Anthropic provider."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

if TYPE_CHECKING:
    from roomkit.providers.anthropic.ai import AnthropicAIProvider
    from roomkit.providers.anthropic.config import AnthropicConfig
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "AnthropicAIProvider": "roomkit.providers.anthropic.ai",
            "AnthropicConfig": "roomkit.providers.anthropic.config",
        },
    )

__all__ = ["AnthropicAIProvider", "AnthropicConfig"]

_deprecate_provider_exports(
    globals(),
    {
        "AnthropicAIProvider": "roomkit_providers.llm.anthropic.Anthropic",
        "AnthropicConfig": "roomkit_providers.llm.anthropic.AnthropicConfig",
    },
)
