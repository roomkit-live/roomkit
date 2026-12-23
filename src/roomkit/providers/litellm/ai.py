"""LiteLLM chat through roomkit-providers."""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel

from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.litellm.config import LiteLLMConfig
from roomkit.providers.openai.ai import OpenAIAIProvider


class LiteLLMAIProvider(OpenAIAIProvider):
    """Use the native LiteLLM chat client with the SDK configuration."""

    _vendor: ClassVar[str] = "litellm"
    _client_name: ClassVar[str] = "LiteLLM"
    _config_type: ClassVar[type[BaseModel]] = LiteLLMConfig

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Empty: a gateway's models are its operator's config, not knowable offline.

        Every deployment names its own aliases and routes, so no curated list
        can describe them, and inheriting OpenAI's would hand out one of their
        context windows for any alias that happened to collide. Empty makes
        :attr:`context_window` ``None``, the honest answer for an alias roomkit
        has never seen. Call :meth:`list_models` for the real set — it asks the
        proxy, which does know.
        """
        return []
