"""Ollama chat compatibility imports. New code can use roomkit_providers.llm.ollama."""

from __future__ import annotations

from roomkit.providers.ollama.ai import OllamaAIProvider
from roomkit.providers.ollama.config import OllamaConfig, ThinkEffort

__all__ = ["OllamaAIProvider", "OllamaConfig", "ThinkEffort"]
