"""Anthropic provider."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.anthropic.ai import AnthropicAIProvider
from roomkit.providers.anthropic.config import AnthropicConfig

__all__ = ["AnthropicAIProvider", "AnthropicConfig"]

_deprecate_provider_exports(
    globals(),
    {
        "AnthropicAIProvider": "roomkit_providers.llm.anthropic.Anthropic",
        "AnthropicConfig": "roomkit_providers.llm.anthropic.AnthropicConfig",
    },
)
