"""Meta chat through roomkit-providers."""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel

from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.meta import models as _catalogue
from roomkit.providers.meta.config import MetaConfig
from roomkit.providers.openai.ai import OpenAIAIProvider


class MetaAIProvider(OpenAIAIProvider):
    """Use the native Meta chat client with the SDK configuration."""

    _vendor: ClassVar[str] = "meta"
    _client_name: ClassVar[str] = "Meta"
    _config_type: ClassVar[type[BaseModel]] = MetaConfig

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Curated, offline catalog of the Muse chat models."""
        return _catalogue.MODELS
