"""llama.cpp provider: a local model RoomKit downloads, starts and stops itself."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import ClassVar, Protocol, cast

from roomkit.providers._native_chat import native_chat
from roomkit.providers.ai.base import AIContext, AIResponse, ModelInfo, StreamEvent
from roomkit.providers.ai.response_schema import schema_for_generate
from roomkit.providers.llamacpp.config import LlamaCppConfig
from roomkit.providers.llamacpp.server import LlamaServer
from roomkit.providers.utils import _aclose_stream
from roomkit.providers.vllm import _openai_config, _VLLMProvider
from roomkit.providers.vllm.config import VLLMConfig


class _ManagedChat(Protocol):
    @property
    def base_url(self) -> str: ...
    async def start(self) -> None: ...


class LlamaCppAIProvider(_VLLMProvider):
    """Run a GGUF model locally through llama.cpp, with nothing to install or start.

    The first request (or :meth:`start`) downloads the pinned llama.cpp build
    for this machine and the model, then starts ``llama-server`` on a free
    local port; :meth:`close` stops it. Everything else — tool calls in the
    model's native format (``--jinja``), streaming, ``enable_thinking`` — is the
    OpenAI-compatible path RoomKit already uses for vLLM.

    Example::

        from roomkit.providers.llamacpp import LlamaCppAIProvider, LlamaCppConfig

        ai = LlamaCppAIProvider(
            LlamaCppConfig(model="unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M")
        )
    """

    _install_extra: ClassVar[str] = "llamacpp"

    def __init__(self, config: LlamaCppConfig) -> None:
        self._native_chat = native_chat(self, config)
        if self._native_chat is None:
            self._server = LlamaServer(config)
        settings = VLLMConfig(
            model=config.model,
            base_url=self.base_url,
            max_tokens=config.max_tokens,
            timeout=config.timeout,
            enable_thinking=config.enable_thinking,
        )
        if self._native_chat is not None:
            self._config = _openai_config(settings)
            return
        super().__init__(settings)

    @property
    def name(self) -> str:
        return "llamacpp"

    @property
    def _provider_name(self) -> str:
        return "llamacpp"

    @property
    def base_url(self) -> str:
        """The local OpenAI-compatible endpoint of the managed ``llama-server``."""
        if self._native_chat is not None:
            return cast(_ManagedChat, self._native_chat).base_url
        return self._server.base_url

    async def start(self) -> None:
        """Download what is missing and start the server now, not on the first request.

        Call it at startup so the first user turn does not wait for the model
        to load. Safe to call more than once.
        """
        if self._native_chat is not None:
            await cast(_ManagedChat, self._native_chat).start()
            return
        await self._server.start()

    async def generate(self, context: AIContext) -> AIResponse:
        # A turn that cannot carry its schema is refused before the server is
        # downloaded or started for it.
        schema_for_generate(
            context,
            supported=self.supports_response_schema,
            with_tools=self.supports_response_schema_with_tools,
            provider=self._provider_name,
        )
        await self.start()
        return await super().generate(context)

    async def generate_structured_stream(self, context: AIContext) -> AsyncIterator[StreamEvent]:
        schema_for_generate(
            context,
            supported=self.supports_response_schema,
            with_tools=self.supports_response_schema_with_tools,
            provider=self._provider_name,
        )
        await self.start()
        stream = super().generate_structured_stream(context)
        try:
            async for event in stream:
                yield event
        finally:
            await _aclose_stream(stream)

    async def list_models(self) -> list[ModelInfo]:
        await self.start()
        return await super().list_models()

    async def close(self) -> None:
        """Close the HTTP client and stop ``llama-server``."""
        try:
            await super().close()
        finally:
            if self._native_chat is None:
                await self._server.stop()
