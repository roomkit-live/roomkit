"""Mistral AI provider."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.mistral.ai import MistralAIProvider
from roomkit.providers.mistral.config import MistralConfig

__all__ = ["MistralAIProvider", "MistralConfig"]

_deprecate_provider_exports(
    globals(),
    {
        "MistralAIProvider": "roomkit_providers.llm.mistral.Mistral",
        "MistralConfig": "roomkit_providers.llm.mistral.MistralConfig",
    },
)
