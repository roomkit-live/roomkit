"""DeepSeek chat through roomkit-providers."""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel

from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.ai.chat_request import ChatDialect
from roomkit.providers.ai.tool_declaration import ToolNameRule
from roomkit.providers.deepseek import models as _catalogue
from roomkit.providers.deepseek.config import DeepSeekConfig
from roomkit.providers.openai.ai import OpenAIAIProvider

# Keep the offline name rule available to tool registries.
DEEPSEEK_TOOL_NAMES = ToolNameRule("deepseek", r"[A-Za-z0-9_-]{1,128}")

# Offline rendering for callers of chat_messages.
DEEPSEEK_CHAT = ChatDialect(thinking_field="reasoning_content", round_thinking_required=True)


class DeepSeekAIProvider(OpenAIAIProvider):
    """Use the native DeepSeek chat client with the SDK configuration."""

    _vendor: ClassVar[str] = "deepseek"
    _client_name: ClassVar[str] = "DeepSeek"
    _config_type: ClassVar[type[BaseModel]] = DeepSeekConfig

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Curated, offline catalog of DeepSeek chat models."""
        return _catalogue.MODELS
