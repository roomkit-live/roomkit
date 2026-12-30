"""Anthropic chat through roomkit-providers."""

from __future__ import annotations

from roomkit.providers._native_chat import NativeChatProvider
from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.ai.tool_declaration import ToolNameRule
from roomkit.providers.anthropic import models as _catalogue
from roomkit.providers.anthropic.config import AnthropicConfig

ANTHROPIC_TOOL_NAMES = ToolNameRule("anthropic", r"[A-Za-z0-9_-]{1,128}")


class AnthropicAIProvider(NativeChatProvider):
    """Use the native Anthropic chat client with the SDK configuration."""

    def __init__(self, config: AnthropicConfig) -> None:
        super().__init__(config, AnthropicConfig, "anthropic", "Anthropic")

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Curated, offline catalog of Claude models."""
        return _catalogue.MODELS
