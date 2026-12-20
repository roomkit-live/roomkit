"""Compatibility entry point for the Ollama client in roomkit-providers."""

from __future__ import annotations

from collections.abc import AsyncIterator
from importlib import import_module

from roomkit.providers._native_chat import ChatProvider, native_answer, native_events
from roomkit.providers._url_refusal import validate_environment_proxies
from roomkit.providers.ai.base import AIContext, AIProvider, AIResponse, ModelInfo, StreamEvent
from roomkit.providers.ollama.config import OllamaConfig
from roomkit.providers.ollama.models import MODELS


class OllamaAIProvider(ChatProvider):
    """Use Ollama's native chat API with the existing RoomKit configuration.

    Install ``roomkit[ollama]`` for inference. Configuration and the offline
    catalogue remain usable with RoomKit alone.
    """

    def __init__(self, config: OllamaConfig) -> None:
        validate_environment_proxies()
        try:
            module = import_module("roomkit_providers.llm.ollama")
        except ModuleNotFoundError as exc:
            if exc.name not in {
                "roomkit_providers",
                "roomkit_providers.llm",
                "roomkit_providers.llm.ollama",
            }:
                raise
            raise ImportError(
                "OllamaAIProvider requires roomkit-providers>=0.3.0. "
                "Install it with pip install roomkit[ollama]"
            ) from exc
        # The binding accepts exact configuration types. Keep application
        # subclasses usable without passing their application-only settings.
        settings = {key: getattr(config, key) for key in OllamaConfig.model_fields}
        self._client: AIProvider = module.Ollama(module.OllamaConfig(**settings))

    @property
    def model_name(self) -> str:
        return self._client.model_name

    @property
    def supports_vision(self) -> bool:
        return self._client.supports_vision

    @property
    def supports_streaming(self) -> bool:
        return self._client.supports_streaming

    @property
    def supports_structured_streaming(self) -> bool:
        return self._client.supports_structured_streaming

    @property
    def supports_response_schema(self) -> bool:
        return self._client.supports_response_schema

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Return the curated offline snapshot, even without a native client."""
        return list(MODELS)

    async def list_models(self) -> list[ModelInfo]:
        """List the server's installed models and any capabilities it reports."""
        return self._listing(await self._client.list_models())

    async def generate(self, context: AIContext) -> AIResponse:
        return await native_answer(self, self._client, context)

    async def generate_structured_stream(self, context: AIContext) -> AsyncIterator[StreamEvent]:
        async with native_events(self, self._client, context) as stream:
            async for event in stream:
                yield event

    async def close(self) -> None:
        await self._client.close()
