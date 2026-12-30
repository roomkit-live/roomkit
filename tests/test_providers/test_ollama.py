"""The SDK's Ollama entry point against a local /api/chat server."""

from __future__ import annotations

import json
import sys
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from roomkit.providers.ai.base import (
    AIContext,
    AIImagePart,
    AIMessage,
    AITextPart,
    AIThinkingPart,
    AITool,
    AIToolResultPart,
    ProviderError,
    StreamDone,
    StreamTextDelta,
    StreamToolCall,
)
from roomkit.providers.ai.response_schema import ResponseSchemaError
from roomkit.providers.ollama import OllamaAIProvider, OllamaConfig
from tests.environment_proxies import set_proxy_environment
from tests.test_providers.sms_wire import failed_endpoint
from tests.text_conformance.loopback import ChatServer, chat_server


class TestOllamaConfig:
    def test_defaults(self) -> None:
        config = OllamaConfig()
        assert config.host == "http://localhost:11434"
        assert config.model == "llama3.2"
        assert config.max_tokens is None
        assert config.timeout == 120.0
        assert config.think is None
        assert config.keep_alive is None
        assert config.num_ctx is None
        assert config.top_p is None
        assert config.top_k is None
        assert config.min_p is None
        assert config.api_key is None
        assert config.headers is None

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [("-1", -1), ("0", 0), ("300", 300), (" -1 ", -1), (-1, -1), (5, 5)],
    )
    def test_numeric_keep_alive_coerced_to_int(self, raw: object, expected: int) -> None:
        # A unit-less integer must reach Ollama as an int — "-1"/"0" as a string
        # fail the server's Go-duration parser and are silently ignored.
        config = OllamaConfig(keep_alive=raw)  # type: ignore[arg-type]
        assert config.keep_alive == expected
        assert isinstance(config.keep_alive, int)

    @pytest.mark.parametrize("raw", ["5m", "30s", "1h", "1h30m"])
    def test_duration_string_keep_alive_passes_through(self, raw: str) -> None:
        config = OllamaConfig(keep_alive=raw)
        assert config.keep_alive == raw

    def test_api_key_is_secret(self) -> None:
        config = OllamaConfig(api_key="super-secret-xyz")
        assert config.api_key is not None
        assert config.api_key.get_secret_value() == "super-secret-xyz"
        # SecretStr masks the value in repr so it never leaks into logs.
        assert "super-secret-xyz" not in repr(config)

    def test_overrides(self) -> None:
        config = OllamaConfig(
            host="http://example:11434",
            model="qwen3:8b",
            think=True,
            num_ctx=4096,
            top_p=0.95,
            top_k=40,
            min_p=0.2,
            keep_alive="5m",
        )
        assert config.host == "http://example:11434"
        assert config.model == "qwen3:8b"
        assert config.think is True
        assert config.num_ctx == 4096
        assert config.top_p == 0.95
        assert config.top_k == 40
        assert config.min_p == 0.2
        assert config.keep_alive == "5m"


_VERDICT: dict[str, Any] = {
    "type": "object",
    "properties": {"label": {"type": "string", "enum": ["yes", "no"]}},
    "required": ["label"],
    "additionalProperties": False,
}


def test_missing_binding_reports_catalogue_and_client_requirements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert OllamaAIProvider.available_models()
    set_proxy_environment(monkeypatch)
    monkeypatch.setitem(sys.modules, "roomkit_providers.llm.ollama", None)
    with pytest.raises(ModuleNotFoundError, match=r"roomkit-providers>=0\.31\.0"):
        OllamaAIProvider.available_models()
    with pytest.raises(ImportError, match=r"pip install roomkit\[ollama\]"):
        OllamaAIProvider(OllamaConfig())


def _context(**options: Any) -> AIContext:
    options.setdefault("messages", [AIMessage(role="user", content="Hi")])
    return AIContext(**options)


def _answer(content: str = "ok", reason: str = "stop", **message: Any) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "qwen3:8b",
            "message": {"role": "assistant", "content": content, **message},
            "done": True,
            "done_reason": reason,
            "prompt_eval_count": 11,
            "eval_count": 7,
        },
    )


@pytest.fixture
async def server(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[ChatServer]:
    async with chat_server(monkeypatch) as endpoint:
        endpoint.answer = lambda _: _answer()
        yield endpoint


def _provider(server: ChatServer, **options: Any) -> OllamaAIProvider:
    provider = OllamaAIProvider(OllamaConfig(host=server.url, model="qwen3:8b", **options))
    server.clients.append(provider)
    return provider


async def test_sdk_subclasses_and_native_client_share_the_wire(
    server: ChatServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class AppConfig(OllamaConfig):
        local_only: str = "private"

    class AppProvider(OllamaAIProvider):
        pass

    # Even with the old package installed, do not select it.
    monkeypatch.setitem(sys.modules, "ollama", object())
    config = AppConfig(
        host=server.url,
        model="qwen3:8b",
        max_tokens=128,
        keep_alive="-1",
        num_ctx=4096,
        top_k=40,
        top_p=0.95,
        min_p=0.1,
    )
    provider = AppProvider(config)
    server.clients.append(provider)
    config.model = "changed"
    response = await provider.generate(
        _context(system_prompt="Be brief", max_tokens=64, temperature=0.2)
    )
    [request] = server.requests
    assert (request.method, request.url.path) == ("POST", "/api/chat")
    body = json.loads(request.content)
    assert body["model"] == provider.model_name == "qwen3:8b"
    assert body["messages"][0] == {"role": "system", "content": "Be brief"}
    assert body["keep_alive"] == -1
    assert body["options"] == {
        "num_predict": 64,
        "num_ctx": 4096,
        "temperature": 0.2,
        "top_k": 40,
        "top_p": 0.95,
        "min_p": 0.1,
    }
    assert "format" not in body and b"private" not in request.content
    assert response.content == "ok"
    assert response.usage == {"input_tokens": 11, "output_tokens": 7}


@pytest.mark.parametrize(
    ("key", "header", "expected"),
    [
        ("key", "Basic custom", "Bearer key"),
        (None, "Basic custom", "Basic custom"),
        (None, None, "Bearer from-env"),
    ],
)
async def test_authorization_order(
    server: ChatServer,
    monkeypatch: pytest.MonkeyPatch,
    key: str | None,
    header: str | None,
    expected: str,
) -> None:
    monkeypatch.setenv("OLLAMA_API_KEY", "from-env")
    headers = {"X-Env": "local"}
    if header:
        headers["Authorization"] = header
    await _provider(server, api_key=key, headers=headers).generate(_context())
    [request] = server.requests
    assert request.headers["authorization"] == expected
    assert request.headers["x-env"] == "local"


@pytest.mark.parametrize(
    ("think", "turn", "sent"),
    [
        ("high", {"thinking_budget": 0}, False),
        ("high", {"thinking_budget": 4096}, "high"),
        ("high", {"reasoning_effort": "low"}, "low"),
        ("high", {"reasoning_effort": "xhigh"}, "high"),
        ("high", {"enable_thinking": False}, False),
        ("high", {"reasoning_effort": "none"}, False),
        (True, {"thinking_budget": 0}, False),
        (False, {"enable_thinking": True}, True),
        # A model with no configured level may take none: Ollama refuses a
        # level there, so the turn's is not sent.
        (None, {"reasoning_effort": "low"}, None),
        (None, {}, None),
        ("medium", {}, "medium"),
        ("low", {}, "low"),
        (False, {}, False),
        (True, {}, True),
    ],
)
async def test_ollama_think_yields_to_the_turn(
    server: ChatServer, think: Any, turn: dict[str, Any], sent: Any
) -> None:
    await _provider(server, think=think).generate(_context(**turn))
    body = json.loads(server.requests[0].content)
    assert body.get("think") == sent
    if sent is None:
        assert "think" not in body


async def test_installed_models_keep_their_capabilities_when_a_probe_fails(
    server: ChatServer,
) -> None:
    def reply(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"model": "qwen3:8b"}, {"model": "custom"}]}
            )
        if request.url.path == "/api/show" and json.loads(request.content)["model"] == "qwen3:8b":
            return httpx.Response(
                200, json={"model_info": {}, "capabilities": ["completion", "tools"]}
            )
        return httpx.Response(404, json={"error": "missing"})

    server.answer = reply
    models = await _provider(server).list_models()
    assert [(m.id, m.capabilities) for m in models] == [
        ("qwen3:8b", ["completion", "tools"]),
        ("custom", []),
    ]


async def test_replay_reasoning_and_tool_result_image(server: ChatServer) -> None:
    context = _context(
        messages=[
            AIMessage(
                role="assistant",
                content=[
                    AIThinkingPart(thinking="first "),
                    AIThinkingPart(thinking="second"),
                    AITextPart(text="Done."),
                ],
            ),
            AIMessage(
                role="tool",
                content=[
                    AIToolResultPart(
                        tool_call_id="c",
                        name="screenshot",
                        result=[AIImagePart(url="data:image/png;base64,QUJD")],
                    )
                ],
            ),
        ]
    )
    await _provider(server).generate(context)
    messages = json.loads(server.requests[0].content)["messages"]
    assert messages[0]["thinking"] == "first second"
    assert messages[-2] == {
        "role": "tool",
        "content": "[see image below]",
        "tool_name": "screenshot",
    }
    assert messages[-1]["role"] == "user"
    assert not messages[-1].get("content")
    assert messages[-1]["images"] == ["QUJD"]


async def test_invalid_image_is_refused_before_delivery(server: ChatServer) -> None:
    message = AIMessage(role="user", content=[AIImagePart(url="data:image/png;base64,not*base64")])
    with pytest.raises(ProviderError) as error:
        await _provider(server).generate(_context(messages=[message]))
    assert not error.value.retryable and error.value.provider == "ollama"
    assert not server.requests


async def test_native_tool_calls_keep_distinct_ids_and_empty_names(server: ChatServer) -> None:
    calls = [{"function": {"name": name, "arguments": {}}} for name in ["now", "now", ""]]
    server.answer = lambda _: _answer(tool_calls=calls)
    provider = _provider(server)
    answer = await provider.generate(_context())
    stream = [
        e
        async for e in provider.generate_structured_stream(_context())
        if isinstance(e, StreamToolCall)
    ]
    for group in (answer.tool_calls, stream):
        assert [call.name for call in group] == ["now", "now", ""]
        assert len({call.id for call in group}) == 3


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(
    ("content", "reason", "failure"),
    [
        ('{"label": "no"}', "stop", None),
        ('{"label": "n', "length", "truncated"),
        ("No.", "stop", "invalid_json"),
    ],
)
async def test_response_schema_is_checked_before_done(
    server: ChatServer, stream: bool, content: str, reason: str, failure: str | None
) -> None:
    server.answer = lambda _: _answer(content, reason)
    context = _context(response_schema=_VERDICT)
    provider = _provider(server)
    events = []

    async def consume() -> None:
        if stream:
            async for event in provider.generate_structured_stream(context):
                events.append(event)
            assert isinstance(events[-1], StreamDone)
            assert "".join(e.text for e in events if isinstance(e, StreamTextDelta)) == content
        else:
            assert (await provider.generate(context)).content == content

    if failure:
        with pytest.raises(ResponseSchemaError) as error:
            await consume()
        assert error.value.reason == failure
        assert not any(isinstance(e, StreamDone) for e in events)
    else:
        await consume()
    assert json.loads(server.requests[0].content)["format"] == _VERDICT


async def test_malformed_tool_name_is_not_an_executable_call(server: ChatServer) -> None:
    server.answer = lambda _: _answer(tool_calls=[{"function": {"name": None, "arguments": {}}}])
    with pytest.raises(ProviderError) as error:
        await _provider(server).generate(_context())
    assert not error.value.retryable


async def test_nested_tools_survive_the_request(server: ChatServer) -> None:
    parameters = {
        "type": "object",
        "properties": {
            "booking": {
                "type": "object",
                "required": ["guest"],
                "properties": {
                    "guest": {"type": "string"},
                    "rooms": {"type": "array", "items": {"type": "integer"}},
                },
            }
        },
    }
    tool = AITool(name="book", description="Book a room", parameters=parameters)
    provider = _provider(server)
    await provider.generate(_context(tools=[tool]))
    assert [part async for part in provider.generate_stream(_context(tools=[tool]))] == ["ok"]
    for request in server.requests:
        [sent] = json.loads(request.content)["tools"]
        assert sent["function"]["parameters"] == parameters


async def test_schema_and_tools_are_refused_before_delivery(server: ChatServer) -> None:
    context = _context(response_schema=_VERDICT, tools=[AITool(name="now", description="time")])
    with pytest.raises(ResponseSchemaError) as exc:
        await _provider(server).generate(context)
    assert exc.value.reason == "unsupported"
    assert not server.requests


@pytest.mark.parametrize("failure", ["refused", "dropped", "timeout"])
@pytest.mark.parametrize("stream", [True, False])
async def test_native_transport_failure_is_retryable(
    monkeypatch: pytest.MonkeyPatch, failure: str, stream: bool
) -> None:
    pytest.importorskip("roomkit_providers")
    set_proxy_environment(monkeypatch)
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    async with failed_endpoint(failure) as url:
        provider = OllamaAIProvider(OllamaConfig(host=url, timeout=0.05))
        try:
            with pytest.raises(ProviderError) as error:
                if stream:
                    _ = [part async for part in provider.generate_stream(_context())]
                else:
                    await provider.generate(_context())
            assert error.value.retryable
            assert error.value.status_code is None
        finally:
            await provider.close()


async def test_failed_model_listing_has_the_same_error_contract_as_chat(
    server: ChatServer,
) -> None:
    server.answer = lambda _: httpx.Response(500, json={"error": "listing failed"})
    with pytest.raises(ProviderError) as error:
        await _provider(server).list_models()
    assert error.value.status_code == 500
    assert error.value.retryable
    assert error.value.provider == "ollama"


async def test_early_exit_and_close_reach_the_native_client(
    server: ChatServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from roomkit_providers.llm.ollama import Ollama

    released = False
    closed = False

    async def events(self: Ollama, context: AIContext) -> AsyncIterator[StreamTextDelta]:
        nonlocal released
        try:
            yield StreamTextDelta(text="First")
            yield StreamTextDelta(text="Last")
        finally:
            released = True

    close = Ollama.close

    async def track_close(self: Ollama) -> None:
        nonlocal closed
        await close(self)
        closed = True

    monkeypatch.setattr(Ollama, "generate_structured_stream", events)
    monkeypatch.setattr(Ollama, "close", track_close)
    provider = OllamaAIProvider(OllamaConfig(host=server.url))
    try:
        stream = provider.generate_stream(_context())
        assert await anext(stream) == "First"
        await stream.aclose()
        assert released
    finally:
        await provider.close()
    assert closed
