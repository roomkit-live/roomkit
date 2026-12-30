"""Exercise the Mistral compatibility constructor on its native HTTP wire."""

from __future__ import annotations

import json
import sys
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from roomkit.providers.ai.base import (
    AIContext,
    AIImagePart,
    AIMessage,
    AITextPart,
    AIThinkingPart,
    AITool,
    AIToolCallPart,
    AIToolResultPart,
    ProviderError,
    StreamDone,
    StreamTextDelta,
    StreamToolCall,
)
from roomkit.providers.ai.response_schema import ResponseSchemaError
from roomkit.providers.mistral import MistralAIProvider, MistralConfig
from tests.environment_proxies import set_proxy_environment
from tests.test_providers.sms_wire import failed_endpoint
from tests.text_conformance.loopback import ChatServer, chat_server
from tests.text_conformance.mistral_wire import _events
from tests.text_conformance.script import Call, Finish, Script

_VERDICT: dict[str, Any] = {
    "type": "object",
    "properties": {"label": {"type": "string", "enum": ["yes", "no"]}},
    "required": ["label"],
    "additionalProperties": False,
}


def test_offline_defaults_and_missing_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    assert MistralAIProvider.available_models()
    set_proxy_environment(monkeypatch)
    monkeypatch.setitem(sys.modules, "roomkit_providers.llm.mistral", None)
    config = MistralConfig(api_key="sample-key")
    assert config.model == "mistral-large-latest"
    assert config.max_tokens == 1024
    assert config.server_url is None and config.reasoning_effort is None
    with pytest.raises(ModuleNotFoundError, match=r"roomkit-providers>=0\.31\.0"):
        MistralAIProvider.available_models()
    with pytest.raises(ImportError, match=r"pip install roomkit\[mistral\]"):
        MistralAIProvider(config)


def _response(script: Script) -> httpx.Response:
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=_events(script)
    )


@pytest.fixture
async def server(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[ChatServer]:
    async with chat_server(monkeypatch) as endpoint:
        endpoint.answer = lambda _: _response(Script(text="ok"))
        yield endpoint


def _context(**options: Any) -> AIContext:
    options.setdefault("messages", [AIMessage(role="user", content="Hello")])
    return AIContext(**options)


def _provider(server: ChatServer, **options: Any) -> MistralAIProvider:
    config = MistralConfig(api_key="sample-key", server_url=server.url, **options)
    provider = MistralAIProvider(config)
    server.clients.append(provider)
    return provider


async def test_native_request_and_close_with_vendor_installed(
    server: ChatServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from roomkit_providers.llm.mistral import Mistral

    class AppConfig(MistralConfig):
        local_only: str = "private"

    monkeypatch.setitem(sys.modules, "mistralai", object())
    config = AppConfig(api_key="sample-key", model="custom", server_url=server.url)
    provider = MistralAIProvider(config)
    config.model = "changed"
    assert provider.model_name == "custom"
    assert provider.supports_vision and provider.supports_response_schema
    assert provider.supports_streaming and provider.supports_structured_streaming
    close = AsyncMock(wraps=Mistral.close)
    monkeypatch.setattr(Mistral, "close", lambda self: close(self))
    try:
        result = await provider.generate(_context(system_prompt="Be brief.", max_tokens=80))
    finally:
        await provider.close()
    close.assert_awaited_once()
    assert result.content == "ok"
    [request] = server.requests
    assert (request.method, request.url.path) == ("POST", "/v1/chat/completions")
    assert request.headers["authorization"] == "Bearer sample-key"
    body = json.loads(request.content)
    assert body["model"] == "custom"
    assert body["max_tokens"] == 80 and body["stream"] is True
    assert body["messages"][0] == {"role": "system", "content": "Be brief."}
    assert "local_only" not in body and "reasoning_effort" not in body


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ({}, "high"),
        ({"thinking_budget": 0}, "none"),
        ({"enable_thinking": False}, "none"),
        ({"reasoning_effort": "none"}, "none"),
        ({"thinking_budget": 4096}, "high"),
        ({"thinking_budget": 4096, "reasoning_effort": "low"}, "low"),
        ({"reasoning_effort": "low"}, "low"),
    ],
)
async def test_effort_overrides_on_tool_turns(
    server: ChatServer, settings: dict[str, Any], expected: str
) -> None:
    tools = [AITool(name=name, description="Read") for name in ("files.read", "ns:tool")]
    provider = _provider(server, reasoning_effort="high")
    await provider.generate(_context(tools=tools, **settings))
    body = json.loads(server.requests[0].content)
    assert body["reasoning_effort"] == expected
    # Compatible gateways decide which names they accept.
    assert [tool["function"]["name"] for tool in body["tools"]] == ["files.read", "ns:tool"]


@pytest.mark.parametrize("url", [None, "https://api.mistral.ai", "https://api.mistral.ai:443/"])
async def test_vendor_rules_apply_before_delivery(
    server: ChatServer, monkeypatch: pytest.MonkeyPatch, url: str | None
) -> None:
    monkeypatch.setenv("HTTPS_PROXY", server.url)
    provider = MistralAIProvider(MistralConfig(api_key="sample-key", server_url=url))
    server.clients.append(provider)
    tools = [AITool(name="files.read", description="ok"), AITool(name="ns:tool", description="no")]
    with pytest.raises(ProviderError, match="ns:tool") as error:
        await provider.generate(_context(tools=tools))
    assert error.value.before_request and not error.value.retryable
    assert not server.requests


async def test_image_results_and_private_reasoning(server: ChatServer) -> None:
    image = "data:image/png;base64,SU1HREFUQQ=="
    messages = [
        AIMessage(
            role="assistant",
            content=[
                AIThinkingPart(thinking="private"),
                AITextPart(text="Checking."),
                AIToolCallPart(id="t1", name="lookup", arguments={}),
                AIToolCallPart(id="t2", name="shot", arguments={}),
            ],
        ),
        AIMessage(
            role="tool",
            content=[
                AIToolResultPart(tool_call_id="t1", name="lookup", result="hello"),
                AIToolResultPart(
                    tool_call_id="t2",
                    name="shot",
                    result=[AITextPart(text="screen"), AIImagePart(url=image)],
                ),
            ],
        ),
    ]
    await _provider(server).generate(_context(messages=messages))
    first, *rest = json.loads(server.requests[0].content)["messages"]
    assert first["content"] == "Checking."
    assert [call["id"] for call in first["tool_calls"]] == ["t1", "t2"]
    assert rest == [
        {"role": "tool", "tool_call_id": "t1", "name": "lookup", "content": "hello"},
        {"role": "tool", "tool_call_id": "t2", "name": "shot", "content": "screen"},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": image}}]},
    ]


async def test_invalid_image_fails_before_delivery(server: ChatServer) -> None:
    image = AIImagePart(url="data:image/png;base64,not*base64")
    with pytest.raises(ProviderError, match="not valid base64") as error:
        await _provider(server).generate(
            _context(messages=[AIMessage(role="user", content=[image])])
        )
    assert not error.value.retryable and error.value.provider == "mistral"
    assert not server.requests


async def test_whole_calls_at_index_zero_without_ids_stay_distinct(server: ChatServer) -> None:
    calls = (
        Call("roll_die", '{"sides":6}', index=0, id="null"),
        Call("roll_die", '{"sides":20}', index=0, id="null", as_object=True),
    )
    server.answer = lambda _: _response(Script(calls=calls, finish="tool"))
    events = _provider(server).generate_structured_stream(_context())
    received = [event async for event in events if isinstance(event, StreamToolCall)]
    assert [call.arguments for call in received] == [{"sides": 6}, {"sides": 20}]
    ids = {call.id for call in received}
    assert len(ids) == 2 and "null" not in ids


async def test_response_schema_in_both_modes(server: ChatServer) -> None:
    text = '{"label": "yes"}'
    server.answer = lambda _: _response(Script(text=text))
    provider = _provider(server)
    request = _context(response_schema=_VERDICT)
    assert (await provider.generate(request)).content == text
    events = [event async for event in provider.generate_structured_stream(request)]
    assert isinstance(events[-1], StreamDone)
    assert "".join(event.text for event in events if isinstance(event, StreamTextDelta)) == text
    assert len(server.requests) == 2
    for sent in server.requests:
        assert json.loads(sent.content)["response_format"] == {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": _VERDICT, "strict": True},
        }


@pytest.mark.parametrize(
    ("finish", "reason"),
    [("cut", "truncated"), ("context", "truncated"), ("stop", "invalid_json")],
)
async def test_invalid_document_never_completes(
    server: ChatServer, finish: Finish, reason: str
) -> None:
    server.answer = lambda _: _response(Script(text='{"label":"y', finish=finish))
    provider = _provider(server)
    request = _context(response_schema=_VERDICT)
    with pytest.raises(ResponseSchemaError) as whole:
        await provider.generate(request)
    assert whole.value.reason == reason
    with pytest.raises(ResponseSchemaError) as stream:
        async for event in provider.generate_structured_stream(request):
            assert not isinstance(event, StreamDone)
    assert stream.value.reason == reason


async def test_model_discovery_keeps_catalogue_and_live_metadata(server: ChatServer) -> None:
    cards = [
        {"id": "mistral-large-latest"},
        {"id": "ft:xyz", "name": "Local model", "max_context_length": 4096},
        {"id": "voxtral-mini-transcribe-realtime-2602"},
        {"id": "voxtral-mini-tts-latest"},
    ]
    server.answer = lambda _: httpx.Response(200, json={"data": cards})
    provider = _provider(server)
    models = {model.id: model for model in await provider.list_models()}
    assert models["mistral-large-latest"].display_name == "Mistral Large 4"
    assert models["ft:xyz"].display_name == "Local model"
    assert models["ft:xyz"].context_window == 4096
    assert models["voxtral-mini-transcribe-realtime-2602"].capabilities == ["transcription"]
    assert models["voxtral-mini-tts-latest"].capabilities == ["speech"]
    server.answer = lambda _: httpx.Response(401, json={"message": "unauthorized"})
    with pytest.raises(ProviderError) as error:
        await provider.list_models()
    assert error.value.status_code == 401 and not error.value.retryable


@pytest.mark.parametrize("failure", ["refused", "dropped"])
@pytest.mark.parametrize("stream", [True, False])
async def test_failed_transport_is_retryable(
    monkeypatch: pytest.MonkeyPatch, failure: str, stream: bool
) -> None:
    pytest.importorskip("roomkit_providers")
    set_proxy_environment(monkeypatch)
    async with failed_endpoint(failure) as url:
        provider = MistralAIProvider(MistralConfig(api_key="sample-key", server_url=url))
        try:
            with pytest.raises(ProviderError) as error:
                if stream:
                    _ = [part async for part in provider.generate_stream(_context())]
                else:
                    await provider.generate(_context())
            assert error.value.retryable and error.value.status_code is None
        finally:
            await provider.close()
