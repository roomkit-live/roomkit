"""XAI chat through roomkit-providers."""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel

from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.openai.ai import OpenAIAIProvider
from roomkit.providers.xai import models as _catalogue
from roomkit.providers.xai.config import XAIConfig


class XAIAIProvider(OpenAIAIProvider):
    """Use the native XAI chat client with the SDK configuration."""

    _vendor: ClassVar[str] = "xai"
    _client_name: ClassVar[str] = "XAI"
    _config_type: ClassVar[type[BaseModel]] = XAIConfig

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Curated, offline catalog of Grok chat/multimodal models."""
        return _catalogue.MODELS
