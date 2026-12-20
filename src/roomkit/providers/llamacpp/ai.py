"""Managed local GGUF chat through roomkit-providers."""

from __future__ import annotations

from typing import Protocol, cast

from roomkit.providers._native_chat import NativeChatProvider
from roomkit.providers._url_refusal import validate_environment_proxies
from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.llamacpp.config import LlamaCppConfig


class _ManagedChat(Protocol):
    @property
    def base_url(self) -> str: ...
    async def start(self) -> None: ...


class LlamaCppAIProvider(NativeChatProvider):
    """Run a local GGUF model using the native provider's managed server.

    The first request or :meth:`start` fetches the pinned build and model
    if needed. Call :meth:`close` to stop the server.
    """

    def __init__(self, config: LlamaCppConfig) -> None:
        super().__init__(config, LlamaCppConfig, "llamacpp", "LlamaCpp")

    @property
    def name(self) -> str:
        return "llamacpp"

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """The local server's model list is only available at runtime."""
        return []

    @property
    def base_url(self) -> str:
        """The local OpenAI-compatible endpoint of the managed server."""
        return cast(_ManagedChat, self._client).base_url

    async def start(self) -> None:
        """Load the model before the first request. Safe to call more than once."""
        validate_environment_proxies()
        await cast(_ManagedChat, self._client).start()
