"""OpenRouter chat through roomkit-providers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit.providers._native_chat import NativeChatProvider
from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.openai.ai import OpenAIAIProvider
from roomkit.providers.openrouter import models as _catalogue
from roomkit.providers.openrouter.config import OpenRouterConfig

if TYPE_CHECKING:
    import httpx2


class OpenRouterAIProvider(OpenAIAIProvider):
    """Use the native OpenRouter chat client with the SDK configuration."""

    _vendor = "openrouter"

    def __init__(
        self, config: OpenRouterConfig, *, transport: httpx2.AsyncBaseTransport | None = None
    ) -> None:
        NativeChatProvider.__init__(
            self, config, OpenRouterConfig, self._vendor, "OpenRouter", transport=transport
        )
        self._official = False

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Curated, offline snapshot of popular OpenRouter model slugs.

        A small representative slice — see :meth:`list_models` for the full,
        always-current catalog OpenRouter exposes live.
        """
        return _catalogue.MODELS
