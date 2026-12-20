"""Select an installed chat implementation without replacing a host's HTTP stack."""

from __future__ import annotations

import os
import sys
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from importlib import import_module
from importlib.util import find_spec

from pydantic import BaseModel

from roomkit.providers.ai.base import (
    AIContext,
    AIProvider,
    AIResponse,
    StreamEvent,
    StreamTextDelta,
)
from roomkit.providers.utils import _aclose_stream


class ChatProvider(AIProvider):
    """Common text view for the SDK clients that also support structured events."""

    _native_chat: AIProvider | None = None

    async def generate_stream(self, context: AIContext) -> AsyncIterator[str]:
        """Yield text deltas and release the underlying response on interruption."""
        stream = self.generate_structured_stream(context)
        try:
            async for event in stream:
                if isinstance(event, StreamTextDelta):
                    yield event.text
        finally:
            await _aclose_stream(stream)


# The SDK constructor, the optional package it uses, and the
# binding which accepts that constructor's configuration. Only exact SDK
# classes opt in. Subclasses can have their own request or transport hooks.
_CLIENTS = {
    "AnthropicAIProvider": ("anthropic", "anthropic", "Anthropic"),
    "AzureAIProvider": ("openai", "azure", "AzureAI"),
    "CerebrasAIProvider": ("openai", "cerebras", "Cerebras"),
    "DeepSeekAIProvider": ("openai", "deepseek", "DeepSeek"),
    "GeminiAIProvider": ("google.genai", "gemini", "Gemini"),
    "KimiAIProvider": ("openai", "kimi", "Kimi"),
    "LiteLLMAIProvider": ("openai", "litellm", "LiteLLM"),
    "LlamaCppAIProvider": ("openai", "llamacpp", "LlamaCpp"),
    "MetaAIProvider": ("openai", "meta", "Meta"),
    "MiniMaxAIProvider": ("openai", "minimax", "MiniMax"),
    "MistralAIProvider": ("mistralai", "mistral", "Mistral"),
    "OllamaAIProvider": ("ollama", "ollama", "Ollama"),
    "OpenAIAIProvider": ("openai", "openai", "OpenAI"),
    "OpenRouterAIProvider": ("openai", "openrouter", "OpenRouter"),
    "PolarGridAIProvider": ("polargrid", "polargrid", "PolarGrid"),
    "QwenAIProvider": ("openai", "qwen", "Qwen"),
    "GeminiVertexProvider": ("google.genai", "vertex", "GeminiVertex"),
    "_VLLMProvider": ("openai", "vllm", "VLLM"),
    "XAIAIProvider": ("openai", "xai", "XAI"),
}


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
            raise ValueError(f"{mode} requires the Google SDK or an explicit Vertex client")
    gateway = _GATEWAYS.get(vendor)
    if gateway and os.getenv(gateway) and not getattr(config, "base_url", None):
        raise ValueError(
            f"The native client cannot honor {gateway}. Install the vendor SDK "
            "or set an explicit endpoint on a configuration that supports it."
        )


def _installed(name: str) -> bool:
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return find_spec(name) is not None
    except ModuleNotFoundError as exc:
        # Looking up google.genai first resolves the google namespace package.
        if exc.name == "google" and name == "google.genai":
            return False
        raise


def chat_backend[C: BaseModel](
    owner: AIProvider, config: C, *, transport: object | None = None
) -> tuple[C, AIProvider | None]:
    """Keep displayed model and capability flags in sync with the binding's snapshot.

    An SDK client keeps its original configuration. Native clients read the
    values once. Retain callable token sources by reference in both cases.
    """
    client = native_chat(owner, config, transport=transport)
    return (config.model_copy(), client) if client is not None else (config, None)


def native_chat(
    owner: AIProvider, config: BaseModel, *, transport: object | None = None
) -> AIProvider | None:
    """Use the binding only in the absence of the vendor SDK.

    Choose before building a client. Never retry configuration or request
    failures through a different client, and never drop a supplied transport.
    """
    if transport is not None or not _installed("roomkit_providers"):
        return None
    cls = type(owner)
    entry = _CLIENTS.get(cls.__name__)
    if entry is None:
        return None
    package, vendor, name = entry
    source = {"vertex": "gemini.vertex", "vllm": "vllm"}.get(vendor, f"{vendor}.ai")
    if cls.__module__ != f"roomkit.providers.{source}":
        return None
    # An explicit import block also reserves the SDK path. Respect that
    # decision instead of selecting another HTTP client behind the host.
    if package in sys.modules or _installed(package):
        return None
    _check_destination(vendor, config)
    module = import_module(f"roomkit_providers.llm.{vendor}")
    return getattr(module, name)(config)


async def native_answer(owner: AIProvider, client: AIProvider, context: AIContext) -> AIResponse:
    """Channels attach telemetry after construction."""
    client._telemetry = owner._telemetry
    return await client.generate(context)


@asynccontextmanager
async def native_events(
    owner: AIProvider, client: AIProvider, context: AIContext
) -> AsyncGenerator[AsyncIterator[StreamEvent]]:
    """Release the binding's response and token source on early exit too."""
    client._telemetry = owner._telemetry
    stream = client.generate_structured_stream(context)
    try:
        yield stream
    finally:
        await _aclose_stream(stream)
