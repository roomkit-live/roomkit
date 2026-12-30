"""Kimi chat through roomkit-providers."""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel

from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.ai.chat_request import ChatDialect
from roomkit.providers.ai.tool_declaration import ToolNameRule
from roomkit.providers.kimi import models as _catalogue
from roomkit.providers.kimi.config import KimiConfig
from roomkit.providers.openai.ai import OpenAIAIProvider

# Keep the offline name rule available to tool registries.
KIMI_TOOL_NAMES = ToolNameRule("kimi", r"[a-zA-Z_][a-zA-Z0-9_-]{0,127}")

# Offline rendering for callers of chat_messages.
KIMI_CHAT = ChatDialect(
    thinking_field="reasoning_content",
    round_thinking_required=True,
    round_thinking_placeholder=" ",
)


class KimiAIProvider(OpenAIAIProvider):
    """Use the native Kimi chat client with the SDK configuration."""

    _vendor: ClassVar[str] = "kimi"
    _client_name: ClassVar[str] = "Kimi"
    _config_type: ClassVar[type[BaseModel]] = KimiConfig

    @property
    def name(self) -> str:
        """Stable provider name in streaming and non-streaming telemetry."""
        return "kimi"

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Offline metadata; use ``list_models()`` for account availability."""
        return _catalogue.MODELS
