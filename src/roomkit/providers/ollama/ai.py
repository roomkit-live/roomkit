"""Compatibility entry point for the Ollama client in roomkit-providers."""

from __future__ import annotations

from roomkit.providers._native_chat import NativeChatProvider
from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.ollama import models as _catalogue
from roomkit.providers.ollama.config import OllamaConfig


class OllamaAIProvider(NativeChatProvider):
    """Use Ollama's native chat API with the existing RoomKit configuration.

    Install ``roomkit[ollama]`` for inference. Configuration and the offline
    catalogue remain usable with RoomKit alone.
    """

    def __init__(self, config: OllamaConfig) -> None:
        super().__init__(config, OllamaConfig, "ollama", "Ollama")

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Return the native snapshot without creating a client."""
        return _catalogue.MODELS
