"""Ollama chat compatibility imports. New code can use roomkit_providers.llm.ollama."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.ollama.ai import OllamaAIProvider
from roomkit.providers.ollama.config import OllamaConfig, ThinkEffort

__all__ = ["OllamaAIProvider", "OllamaConfig", "ThinkEffort"]

_deprecate_provider_exports(
    globals(),
    {
        "OllamaAIProvider": "roomkit_providers.llm.ollama.Ollama",
        "OllamaConfig": "roomkit_providers.llm.ollama.OllamaConfig",
    },
)
