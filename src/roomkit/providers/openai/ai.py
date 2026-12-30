"""OpenAI chat through roomkit-providers."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from pydantic import BaseModel

from roomkit.providers._native_chat import NativeChatProvider
from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.ai.tool_declaration import ToolNameRule
from roomkit.providers.openai import models as _catalogue
from roomkit.providers.openai.config import OpenAIConfig
from roomkit.providers.vendor_endpoint import OPENAI_BASE_URL, is_vendor_endpoint

if TYPE_CHECKING:
    import httpx2

OPENAI_TOOL_NAMES = ToolNameRule("openai", r"[A-Za-z0-9_-]{1,128}")
"""The tool names OpenAI's endpoint accepts (measured 2026-10-02)."""

OPENAI_MAX_TOOLS = 128
"""The most tools OpenAI's endpoint accepts in one request, on the Chat
Completions and the Responses APIs alike, whatever the model: OpenAI documents
128, and answers more with a 400 ("array too long")."""


class OpenAIAIProvider(NativeChatProvider):
    """Use the native OpenAI chat client with the SDK configuration."""

    _vendor: ClassVar[str] = "openai"
    _client_name: ClassVar[str] = "OpenAI"
    _config_type: ClassVar[type[BaseModel]] = OpenAIConfig

    def __init__(
        self, config: OpenAIConfig, *, transport: httpx2.AsyncBaseTransport | None = None
    ) -> None:
        """A trusted httpx2 transport carries all requests and closes with the client."""
        super().__init__(
            config, self._config_type, self._vendor, self._client_name, transport=transport
        )
        self._official = self._vendor == "openai" and is_vendor_endpoint(
            config.base_url, OPENAI_BASE_URL
        )

    @property
    def max_tools(self) -> int | None:
        """Only the official OpenAI endpoint advertises this limit."""
        return OPENAI_MAX_TOOLS if self._official else None

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Curated, offline catalog of OpenAI chat/multimodal models."""
        return _catalogue.MODELS
