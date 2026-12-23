"""Exercise the SDK chat constructors with only the native clients installed."""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from email.parser import BytesParser
from importlib import import_module
from importlib.util import find_spec
from typing import Any
from unittest.mock import Mock

import httpx2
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
from roomkit.providers.anthropic import AnthropicAIProvider, AnthropicConfig
from roomkit.providers.gemini import (
    GeminiAIProvider,
    GeminiConfig,
    GeminiVertexConfig,
    GeminiVertexProvider,
)
from roomkit.providers.llamacpp import LlamaCppAIProvider, LlamaCppConfig
from roomkit.providers.mistral import MistralAIProvider, MistralConfig
from roomkit.providers.openai import OpenAIAIProvider, OpenAIConfig
from roomkit.providers.polargrid import PolarGridAIProvider, PolarGridConfig
from roomkit.providers.vllm import VLLMConfig, create_vllm_provider

pytestmark = pytest.mark.skipif(
    find_spec("roomkit_providers") is None,
    reason="requires the native binding",
)


@pytest.fixture(autouse=True)
def clear_vendor_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    for setting in (
        "OPENAI_BASE_URL",
        "ANTHROPIC_BASE_URL",
        "GOOGLE_GEMINI_BASE_URL",
        "GOOGLE_VERTEX_BASE_URL",
        "GOOGLE_GENAI_USE_VERTEXAI",
        "GOOGLE_GENAI_USE_ENTERPRISE",
    ):
        monkeypatch.delenv(setting, raising=False)


_HTTP_CLIENTS = [
    ("azure", "AzureAI", "AzureAIProvider"),
    ("cerebras", "Cerebras", "CerebrasAIProvider"),
    ("deepseek", "DeepSeek", "DeepSeekAIProvider"),
    ("kimi", "Kimi", "KimiAIProvider"),
    ("litellm", "LiteLLM", "LiteLLMAIProvider"),
    ("meta", "Meta", "MetaAIProvider"),
    ("minimax", "MiniMax", "MiniMaxAIProvider"),
    ("openai", "OpenAI", "OpenAIAIProvider"),
    ("openrouter", "OpenRouter", "OpenRouterAIProvider"),
    ("qwen", "Qwen", "QwenAIProvider"),
    ("vllm", "VLLM", "create_vllm_provider"),
    ("xai", "XAI", "XAIAIProvider"),
]


def _chat_client(module: str, client: str, constructor: str, **kwargs: Any) -> AIProvider:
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
    return getattr(api, constructor)(config(**settings), **kwargs)


@pytest.mark.parametrize(
    ("module", "client", "constructor"),
    [
        *_HTTP_CLIENTS,
        ("anthropic", "Anthropic", "AnthropicAIProvider"),
        ("gemini", "Gemini", "GeminiAIProvider"),
        ("llamacpp", "LlamaCpp", "LlamaCppAIProvider"),
        ("mistral", "Mistral", "MistralAIProvider"),
        ("ollama", "Ollama", "OllamaAIProvider"),
        ("polargrid", "PolarGrid", "PolarGridAIProvider"),
        ("gemini", "GeminiVertex", "GeminiVertexProvider"),
    ],
)
async def test_native_constructors(module: str, client: str, constructor: str) -> None:
    api = import_module(f"roomkit.providers.{module}")
    provider = _chat_client(module, client, constructor)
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


@pytest.mark.parametrize(("module", "client", "constructor"), _HTTP_CLIENTS)
async def test_sdk_transport_receives_authenticated_request(
    module: str, client: str, constructor: str
) -> None:
    requests: list[httpx2.Request] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        data = _chat_answer(json.loads(request.content))
        return httpx2.Response(200, content=data, headers={"Content-Type": "application/json"})

    provider = _chat_client(module, client, constructor, transport=httpx2.MockTransport(answer))
    try:
        reply = await provider.generate(AIContext(messages=[AIMessage(role="user", content="Hi")]))
    finally:
        await provider.close()
    assert reply.content == "Hello"
    [request] = requests
    assert request.url.path.endswith("/chat/completions")
    assert json.loads(request.content)["messages"][-1]["content"] == "Hi"
    assert "sample-key" in (request.headers.get("api-key") or request.headers["authorization"])


def test_transport_never_falls_back_to_a_different_client() -> None:
    invalid: Any = object()
    with pytest.raises(TypeError, match="httpx2.AsyncBaseTransport"):
        OpenAIAIProvider(OpenAIConfig(api_key="sample-key", model="local"), transport=invalid)
    with pytest.raises(TypeError, match="httpx2.AsyncBaseTransport"):
        create_vllm_provider(VLLMConfig(model="local"), transport=invalid)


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
            paths.append(request.decode().strip())
            if request.startswith(b"GET "):
                data = b'{"data":[{"id":"mistral-5-flash"}]}'
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n"
                    + f"Content-Length: {len(data)}\r\n\r\n".encode()
                    + data
                )
                await writer.drain()
                return
            body = json.loads(await reader.readexactly(int(headers["Content-Length"])))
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


async def test_application_subclass_uses_its_parents_native_binding(loopback: None) -> None:
    class CustomClient(OpenAIAIProvider):
        pass

    paths: list[str] = []
    async with _endpoint(paths) as url:
        client = CustomClient(OpenAIConfig(api_key="sample-key", model="local", base_url=url))
        try:
            ctx = AIContext(messages=[AIMessage(role="user", content="Hi")])
            assert (await client.generate(ctx)).content == "Hello"
        finally:
            await client.close()
    assert len(paths) == 1


async def test_polargrid_reports_the_clients_pinned_edge() -> None:
    provider = PolarGridAIProvider(PolarGridConfig(api_key="sample-key", region="yul-02"))
    try:
        edge = await provider.connected_region()
        assert edge.id == "yul-02"
        assert edge in provider.available_regions()
    finally:
        await provider.close()


@pytest.mark.parametrize("kind", ["openai", "llamacpp"])
@pytest.mark.parametrize("structured", [True, False])
async def test_early_exit_releases_the_underlying_stream(
    kind: str, structured: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed = asyncio.Event()

    async def events(self: object, context: AIContext) -> AsyncGenerator[StreamTextDelta]:
        try:
            yield StreamTextDelta(text="First")
            yield StreamTextDelta(text="Last")
        finally:
            closed.set()

    async def start(self: object) -> None:
        pass

    if kind == "llamacpp":
        client = import_module("roomkit_providers.llm.llamacpp").LlamaCpp
        monkeypatch.setattr(client, "start", start)
        provider = LlamaCppAIProvider(LlamaCppConfig(model="example/model:Q4_K_M"))
    else:
        client = import_module("roomkit_providers.llm.openai").OpenAI
        provider = OpenAIAIProvider(OpenAIConfig(api_key="sample-key", model="local"))
    monkeypatch.setattr(client, "generate_structured_stream", events)
    try:
        context = AIContext(messages=[AIMessage(role="user", content="Hello")])
        generate = provider.generate_structured_stream if structured else provider.generate_stream
        stream = generate(context)
        assert inspect.isasyncgen(stream)
        await anext(stream)
        await stream.aclose()
        assert closed.is_set()
    finally:
        await provider.close()


async def test_native_metadata_tracks_the_config_used_at_construction() -> None:
    config = OpenAIConfig(api_key="sample-key", model="model-a", supports_response_schema=True)
    provider = OpenAIAIProvider(config)
    try:
        config.model = "model-b"
        config.supports_response_schema = False
        assert provider.model_name == "model-a"
        assert provider.supports_response_schema
    finally:
        await provider.close()


async def test_live_model_keeps_sdk_catalog_metadata(loopback: None) -> None:
    paths: list[str] = []
    async with _endpoint(paths) as url:
        provider = MistralAIProvider(MistralConfig(api_key="sample-key", server_url=url))
        try:
            models = await provider.list_models()
            catalog = {item.id: item for item in provider.available_models()}
        finally:
            await provider.close()
    assert paths == ["GET /v1/models HTTP/1.1"]
    assert len(models) == 1
    assert models[0].context_window == catalog["mistral-5-flash"].context_window


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("OPENAI_BASE_URL", "https://private.invalid"),
        ("ANTHROPIC_BASE_URL", "https://private.invalid"),
        ("GOOGLE_GEMINI_BASE_URL", "https://private.invalid"),
        ("GOOGLE_VERTEX_BASE_URL", "https://private.invalid"),
        ("GOOGLE_GENAI_USE_VERTEXAI", "true"),
        ("GOOGLE_GENAI_USE_ENTERPRISE", "1"),
    ],
)
def test_gateway_is_never_silently_ignored(
    setting: str, value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(setting, value)
    with pytest.raises(ValueError, match=setting) as error:
        if setting == "OPENAI_BASE_URL":
            OpenAIAIProvider(OpenAIConfig(model="local-test", api_key="sample-key"))
        elif setting == "ANTHROPIC_BASE_URL":
            AnthropicAIProvider(AnthropicConfig(model="local-test", api_key="sample-key"))
        elif setting == "GOOGLE_VERTEX_BASE_URL":
            GeminiVertexProvider(
                GeminiVertexConfig(
                    model="local-test", project="sample-project", location="us-central1"
                )
            )
        else:
            GeminiAIProvider(GeminiConfig(model="local-test", api_key="sample-key"))
    assert "private.invalid" not in str(error.value)


async def test_explicit_gateway_takes_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://private.invalid")
    client = OpenAIAIProvider(
        OpenAIConfig(model="local-test", api_key="sample-key", base_url="http://127.0.0.1:8111/v1")
    )
    await client.close()
