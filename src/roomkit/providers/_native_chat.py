"""Adapt the SDK chat constructors to the native providers."""

from __future__ import annotations

import os
from abc import abstractmethod
from collections.abc import AsyncIterator
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import httpx2

from pydantic import BaseModel

from roomkit.providers._url_refusal import validate_environment_proxies
from roomkit.providers.ai.base import (
    AIContext,
    AIProvider,
    AIResponse,
    ModelInfo,
    StreamEvent,
    StreamTextDelta,
)
from roomkit.providers.utils import _aclose_stream


class ChatProvider(AIProvider):
    """Common text view for the SDK clients that also support structured events."""

    async def generate_stream(self, context: AIContext) -> AsyncIterator[str]:
        """Yield text deltas and release the underlying response on interruption."""
        stream = self.generate_structured_stream(context)
        try:
            async for event in stream:
                if isinstance(event, StreamTextDelta):
                    yield event.text
        finally:
            await _aclose_stream(stream)


_GATEWAYS = {
    "openai": "OPENAI_BASE_URL",
    "anthropic": "ANTHROPIC_BASE_URL",
    "gemini": "GOOGLE_GEMINI_BASE_URL",
    "vertex": "GOOGLE_VERTEX_BASE_URL",
}


def _check_destination(vendor: str, config: BaseModel) -> None:
    """Reject implicit routing the binding cannot honor before handing it a key."""
    if vendor == "gemini":
        mode = "GOOGLE_GENAI_USE_ENTERPRISE"
        if mode not in os.environ:
            mode = "GOOGLE_GENAI_USE_VERTEXAI"
        if os.getenv(mode, "").lower() in {"true", "1"}:
            raise ValueError(f"{mode} requires an explicit Vertex client")
    gateway = _GATEWAYS.get(vendor)
    if gateway and os.getenv(gateway) and not getattr(config, "base_url", None):
        raise ValueError(
            f"The native client cannot honor {gateway}. Set an explicit endpoint "
            "on a configuration that supports it."
        )


class NativeChatProvider(ChatProvider):
    """Delegate to a native client while retaining the SDK's offline catalogue."""

    def __init__(
        self,
        config: BaseModel,
        config_type: type[BaseModel],
        vendor: str,
        client: str,
        *,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        _check_destination(vendor, config)
        if transport is None:
            validate_environment_proxies()
        path = f"roomkit_providers.llm.{vendor}"
        try:
            module = import_module(path)
        except ModuleNotFoundError as exc:
            if exc.name not in {"roomkit_providers", "roomkit_providers.llm", path}:
                raise
            extra = {"vertex": "gemini", "qwen": "qwen-ai"}.get(vendor, vendor)
            raise ImportError(
                f"{client} requires roomkit-providers. "
                f"Install it with pip install roomkit[{extra}]"
            ) from exc
        # Preserve callable credentials. Only pass fields of the SDK configuration
        # to the binding, even when an application extends that model.
        if type(config) is not config_type:
            config = config_type.model_validate(
                {key: getattr(config, key) for key in config_type.model_fields}
            )
        constructor = getattr(module, client)
        self._client: AIProvider = (
            constructor(config) if transport is None else constructor(config, transport=transport)
        )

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

    @property
    def supports_deferred_tools(self) -> bool:
        return self._client.supports_deferred_tools

    @property
    def supports_response_schema_with_tools(self) -> bool:
        return self._client.supports_response_schema_with_tools

    @classmethod
    @abstractmethod
    def available_models(cls) -> list[ModelInfo]:
        """Return the curated offline snapshot without loading the binding."""

    async def list_models(self) -> list[ModelInfo]:
        """Enrich the server's live model list with known catalogue metadata."""
        return self._listing(await self._client.list_models())

    async def generate(self, context: AIContext) -> AIResponse:
        self._client._telemetry = self._telemetry
        return await self._client.generate(context)

    async def generate_structured_stream(self, context: AIContext) -> AsyncIterator[StreamEvent]:
        self._client._telemetry = self._telemetry
        stream = self._client.generate_structured_stream(context)
        try:
            async for event in stream:
                yield event
        finally:
            await _aclose_stream(stream)

    async def close(self) -> None:
        await self._client.close()
