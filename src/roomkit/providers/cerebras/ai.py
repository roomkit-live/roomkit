"""Cerebras chat through roomkit-providers."""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel

from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.cerebras import models as _catalogue
from roomkit.providers.cerebras.config import CerebrasConfig
from roomkit.providers.openai.ai import OpenAIAIProvider


class CerebrasAIProvider(OpenAIAIProvider):
    """Use the native Cerebras chat client with the SDK configuration."""

    _vendor: ClassVar[str] = "cerebras"
    _client_name: ClassVar[str] = "Cerebras"
    _config_type: ClassVar[type[BaseModel]] = CerebrasConfig

    @property
    def name(self) -> str:
        """Stable provider name in streaming and non-streaming telemetry."""
        return "cerebras"

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Offline metadata; use ``list_models()`` for account availability."""
        return _catalogue.MODELS
