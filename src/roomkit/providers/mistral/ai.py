"""Compatibility entry point for the Mistral client in roomkit-providers."""

from __future__ import annotations

from roomkit.providers._native_chat import NativeChatProvider
from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.ai.chat_request import ChatDialect
from roomkit.providers.ai.tool_declaration import ToolNameRule
from roomkit.providers.mistral import models as _catalogue
from roomkit.providers.mistral.config import MistralConfig

# Offline helpers for applications that validate tools or render conversations.
MISTRAL_CHAT = ChatDialect(names_tool_results=True)
MISTRAL_TOOL_NAMES = ToolNameRule("mistral", r"[A-Za-z0-9_.-]+")


class MistralAIProvider(NativeChatProvider):
    """Use Mistral's native chat API with the existing RoomKit configuration.

    Install ``roomkit[mistral]`` for inference. Configuration and the offline
    catalogue remain usable with RoomKit alone.
    """

    def __init__(self, config: MistralConfig) -> None:
        super().__init__(config, MistralConfig, "mistral", "Mistral")

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Return the native snapshot without creating a client."""
        return _catalogue.MODELS
