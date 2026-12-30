"""Mistral AI provider."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

if TYPE_CHECKING:
    from roomkit.providers.mistral.ai import MistralAIProvider
    from roomkit.providers.mistral.config import MistralConfig
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "MistralAIProvider": "roomkit.providers.mistral.ai",
            "MistralConfig": "roomkit.providers.mistral.config",
        },
    )

__all__ = ["MistralAIProvider", "MistralConfig"]

_deprecate_provider_exports(
    globals(),
    {
        "MistralAIProvider": "roomkit_providers.llm.mistral.Mistral",
        "MistralConfig": "roomkit_providers.llm.mistral.MistralConfig",
    },
)
