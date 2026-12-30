"""MiniMax chat through roomkit-providers."""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel

from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.ai.chat_request import ChatDialect
from roomkit.providers.minimax import models as _catalogue
from roomkit.providers.minimax.config import MiniMaxConfig
from roomkit.providers.openai.ai import OpenAIAIProvider

# Offline rendering for callers of chat_messages.
MINIMAX_CHAT = ChatDialect(thinking_field="reasoning_content")


class MiniMaxAIProvider(OpenAIAIProvider):
    """Use the native MiniMax chat client with the SDK configuration."""

    _vendor: ClassVar[str] = "minimax"
    _client_name: ClassVar[str] = "MiniMax"
    _config_type: ClassVar[type[BaseModel]] = MiniMaxConfig

    @property
    def name(self) -> str:
        """Stable provider name in streaming and non-streaming telemetry."""
        return "minimax"

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Offline metadata. ``list_models()`` asks the endpoint's ``/models``,
        which MiniMax's API documents none of."""
        return _catalogue.MODELS
