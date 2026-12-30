"""Qwen chat through roomkit-providers."""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel

from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.openai.ai import OpenAIAIProvider
from roomkit.providers.qwen import models as _catalogue
from roomkit.providers.qwen.config import QwenConfig


class QwenAIProvider(OpenAIAIProvider):
    """Use the native Qwen chat client with the SDK configuration."""

    _vendor: ClassVar[str] = "qwen"
    _client_name: ClassVar[str] = "Qwen"
    _config_type: ClassVar[type[BaseModel]] = QwenConfig

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Curated, offline catalog of Alibaba's hosted Qwen models."""
        return _catalogue.MODELS
