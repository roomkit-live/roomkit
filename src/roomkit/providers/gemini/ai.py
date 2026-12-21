"""Gemini chat through roomkit-providers."""

from __future__ import annotations

from roomkit.providers._native_chat import NativeChatProvider
from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.gemini.config import GeminiConfig
from roomkit.providers.gemini.models import MODELS


class GeminiAIProvider(NativeChatProvider):
    """Use the native Gemini chat client with the SDK configuration."""

    def __init__(self, config: GeminiConfig) -> None:
        super().__init__(config, GeminiConfig, "gemini", "Gemini")

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Curated, offline catalog of Gemini models."""
        return list(MODELS)
