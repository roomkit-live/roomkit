"""Ollama chat compatibility imports. New code can use roomkit_providers.llm.ollama."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

if TYPE_CHECKING:
    from roomkit.providers.ollama.ai import OllamaAIProvider
    from roomkit.providers.ollama.config import OllamaConfig, ThinkEffort
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "OllamaAIProvider": "roomkit.providers.ollama.ai",
            "OllamaConfig": "roomkit.providers.ollama.config",
            "ThinkEffort": "roomkit.providers.ollama.config",
        },
    )

__all__ = ["OllamaAIProvider", "OllamaConfig", "ThinkEffort"]

_deprecate_provider_exports(
    globals(),
    {
        "OllamaAIProvider": "roomkit_providers.llm.ollama.Ollama",
        "OllamaConfig": "roomkit_providers.llm.ollama.OllamaConfig",
    },
)
