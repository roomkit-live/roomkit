"""Exercise the historical chat constructors with only the native clients installed."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from email.parser import BytesParser
from importlib import import_module
from importlib.util import find_spec
from typing import Any
from unittest.mock import Mock

import pytest

from roomkit.providers.ai import (
    AIContext,
    AIMessage,
    AIProvider,
    ProviderError,
    StreamDone,
    StreamTextDelta,
    StreamToolCall,
)
from roomkit.providers.openai import OpenAIAIProvider, OpenAIConfig
from roomkit.providers.vllm import VLLMConfig, create_vllm_provider

pytestmark = pytest.mark.skipif(
    find_spec("roomkit_providers") is None or find_spec("openai") is not None,
    reason="run in the native chat environment without optional vendor SDKs",
)


@pytest.mark.parametrize(
    ("module", "client", "constructor"),
    [
        ("anthropic", "Anthropic", "AnthropicAIProvider"),
        ("azure", "AzureAI", "AzureAIProvider"),
        ("cerebras", "Cerebras", "CerebrasAIProvider"),
        ("deepseek", "DeepSeek", "DeepSeekAIProvider"),
        ("gemini", "Gemini", "GeminiAIProvider"),
        ("kimi", "Kimi", "KimiAIProvider"),
        ("litellm", "LiteLLM", "LiteLLMAIProvider"),
        ("llamacpp", "LlamaCpp", "LlamaCppAIProvider"),
        ("meta", "Meta", "MetaAIProvider"),
        ("minimax", "MiniMax", "MiniMaxAIProvider"),
        ("mistral", "Mistral", "MistralAIProvider"),
        ("ollama", "Ollama", "OllamaAIProvider"),
        ("openai", "OpenAI", "OpenAIAIProvider"),
        ("openrouter", "OpenRouter", "OpenRouterAIProvider"),
        ("polargrid", "PolarGrid", "PolarGridAIProvider"),
        ("qwen", "Qwen", "QwenAIProvider"),
        ("gemini", "GeminiVertex", "GeminiVertexProvider"),
        ("vllm", "VLLM", "create_vllm_provider"),
        ("xai", "XAI", "XAIAIProvider"),
    ],
)
async def test_native_constructors(module: str, client: str, constructor: str) -> None:
    api = import_module(f"roomkit.providers.{module}")
    config = getattr(api, client + "Config")
    values = {
        "api_key": "sample-key",
        "model": "local-test",
        "project": "test-project",
        "location": "us-central1",
        "azure_endpoint": "https://example.openai.azure.com",
    }
    settings = {key: value for key, value in values.items() if key in config.model_fields}
    if client == "GeminiVertex":
        settings.pop("api_key", None)
    if client == "LlamaCpp":
        settings["model"] = "example/model:Q4_K_M"
    provider = getattr(api, constructor)(config(**settings))
    try:
        assert isinstance(provider, AIProvider)
        if client != "VLLM":
            assert isinstance(provider, getattr(api, constructor))
        assert provider.model_name
        assert provider.supports_streaming
        assert provider.supports_structured_streaming
        assert isinstance(provider.supports_vision, bool)
        assert isinstance(provider.supports_response_schema, bool)
        assert isinstance(provider.available_models(), list)
    finally:
        await provider.close()


def test_transport_never_falls_back_to_a_different_client() -> None:
    with pytest.raises(ImportError, match="openai"):
        OpenAIAIProvider(OpenAIConfig(api_key="sample-key", model="local"), transport=object())
    with pytest.raises(ImportError, match="openai"):
        create_vllm_provider(VLLMConfig(model="local"), transport=object())


def _chat_answer(payload: dict[str, Any]) -> bytes:
    if not payload.get("stream"):
        choice = {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello"},
            "finish_reason": "stop",
        }
        return json.dumps({"model": "local", "choices": [choice]}).encode()
    call = {
        "index": 0,
        "id": "c1",
        "type": "function",
        "function": {"name": "lookup", "arguments": '{"order":42}'},
    }
    choices = [
        {"index": 0, "delta": {"role": "assistant", "content": "Checking"}},
        {"index": 0, "delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"},
    ]
    chunks = [json.dumps({"model": "local", "choices": [choice]}) for choice in choices]
    return "".join(f"data: {chunk}\n\n" for chunk in [*chunks, "[DONE]"]).encode()


@asynccontextmanager
async def _endpoint(paths: list[str], *, refused: bool = False) -> AsyncGenerator[str]:
    async def reply(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            request = await reader.readline()
            headers = BytesParser().parsebytes(await reader.readuntil(b"\r\n\r\n"))
            body = json.loads(await reader.readexactly(int(headers["Content-Length"])))
            paths.append(request.decode().strip())
            kind = "text/event-stream" if body.get("stream") else "application/json"
            status = 403 if refused else 200
            data = b'{"error":{"message":"denied"}}' if refused else _chat_answer(body)
            writer.write(
                f"HTTP/1.1 {status} Test\r\nContent-Type: {kind}\r\n"
                f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n".encode()
                + data
            )
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    async with await asyncio.start_server(reply, "127.0.0.1", 0) as server:
        yield f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"


@pytest.fixture
def loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")


@pytest.mark.parametrize("kind", ["openai", "vllm"])
async def test_native_chat_and_tools(kind: str, loopback: None) -> None:
    paths: list[str] = []
    async with _endpoint(paths) as url:
        endpoint = f"{url}/v1"
        if kind == "vllm":
            provider = create_vllm_provider(VLLMConfig(model="local", base_url=endpoint))
        else:
            config = OpenAIConfig(api_key="sample-key", model="local", base_url=endpoint)
            provider = OpenAIAIProvider(config)
        provider._telemetry = telemetry = Mock()
        context = AIContext(messages=[AIMessage(role="user", content="Hello")])
        try:
            answer = await provider.generate(context)
            events = [item async for item in provider.generate_structured_stream(context)]
            words = [word async for word in provider.generate_stream(context)]
        finally:
            await provider.close()
    assert paths == ["POST /v1/chat/completions HTTP/1.1"] * 3
    assert answer.content == "Hello"
    assert words == ["Checking"]
    assert [e.text for e in events if isinstance(e, StreamTextDelta)] == words
    calls = [e for e in events if isinstance(e, StreamToolCall)]
    assert len(calls) == 1
    assert calls[0].name == "lookup"
    assert calls[0].arguments == {"order": 42}
    assert isinstance(events[-1], StreamDone)
    assert telemetry.record_metric.call_count == 3


async def test_failure_uses_one_client(loopback: None) -> None:
    from roomkit.providers.anthropic import AnthropicAIProvider, AnthropicConfig

    paths: list[str] = []
    async with _endpoint(paths, refused=True) as url:
        provider = AnthropicAIProvider(
            AnthropicConfig(api_key="sample-key", model="local", base_url=url)
        )
        context = AIContext(messages=[AIMessage(role="user", content="Hello")])
        try:
            with pytest.raises(ProviderError) as error:
                await provider.generate(context)
        finally:
            await provider.close()
    assert paths == ["POST /v1/messages HTTP/1.1"]
    assert error.value.status_code == 403
    assert "sample-key" not in str(error.value)


def test_application_subclass_keeps_its_sdk_hooks() -> None:
    class CustomClient(OpenAIAIProvider):
        pass

    with pytest.raises(ImportError, match="openai"):
        CustomClient(OpenAIConfig(api_key="sample-key", model="local"))


async def test_polargrid_requires_its_sdk_for_the_connected_edge() -> None:
    from roomkit.providers.polargrid import PolarGridAIProvider, PolarGridConfig

    provider = PolarGridAIProvider(PolarGridConfig(api_key="sample-key"))
    try:
        assert provider.available_regions()
        with pytest.raises(ImportError, match="connected_region"):
            await provider.connected_region()
    finally:
        await provider.close()
