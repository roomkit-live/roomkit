"""Verify retry decisions on the native clients and custom HTTP transports."""

from collections.abc import AsyncIterator
from typing import Any, Literal

import httpx
import httpx2
import pytest

from roomkit.providers.ai.base import (
    AIContext,
    AIMessage,
    AIProvider,
    ProviderError,
    is_transport_failure,
)
from roomkit.providers.anthropic.ai import AnthropicAIProvider
from roomkit.providers.anthropic.config import AnthropicConfig
from roomkit.providers.gemini.ai import GeminiAIProvider
from roomkit.providers.gemini.config import GeminiConfig
from roomkit.providers.openai.ai import OpenAIAIProvider
from roomkit.providers.openai.config import OpenAIConfig
from roomkit.providers.polargrid.ai import PolarGridAIProvider
from roomkit.providers.polargrid.config import PolarGridConfig
from tests.text_conformance.loopback import chat_server

Failure = Literal["refused", "dropped", "client_error"]

_CONTEXT = AIContext(messages=[AIMessage(role="user", content="go")])
_REFUSED = "[Errno 111] Connection refused"


async def _dropped() -> AsyncIterator[bytes]:
    """A body the server stops sending before its first byte."""
    raise httpx2.ReadTimeout("timed out")
    yield b""  # pragma: no cover


def _transport(failure: Failure) -> httpx2.MockTransport:
    def answer(request: Any) -> Any:
        if failure == "refused":
            raise httpx2.ConnectError(_REFUSED, request=request)
        if failure == "dropped":
            headers = {"content-type": "text/event-stream"}
            return httpx2.Response(200, headers=headers, content=_dropped())
        return httpx2.Response(400, json={"error": {"message": "bad request"}})

    return httpx2.MockTransport(answer)


def _openai(failure: Failure) -> AIProvider:
    config = OpenAIConfig(api_key="k", model="gpt-4.1", max_retries=0)
    return OpenAIAIProvider(config, transport=_transport(failure))


_PROVIDERS = {
    "anthropic": lambda: AnthropicAIProvider(
        AnthropicConfig(api_key="k", model="claude-sonnet-5-5")
    ),
    "gemini": lambda: GeminiAIProvider(GeminiConfig(api_key="k")),
    "polargrid": lambda: PolarGridAIProvider(PolarGridConfig(api_key="k", region="yul-02")),
}


async def _error(provider: AIProvider, mode: str) -> ProviderError:
    try:
        with pytest.raises(ProviderError) as raised:
            if mode == "generate":
                await provider.generate(_CONTEXT)
            else:
                async for _ in provider.generate_structured_stream(_CONTEXT):
                    pass
        return raised.value
    finally:
        await provider.close()


@pytest.mark.parametrize("failure", ["refused", "dropped", "client_error"])
@pytest.mark.parametrize("mode", ["generate", "stream"])
@pytest.mark.parametrize("name", ["openai", *_PROVIDERS])
async def test_transport_failure(
    name: str, mode: str, failure: Failure, monkeypatch: pytest.MonkeyPatch
) -> None:
    if name == "openai":
        error = await _error(_openai(failure), mode)
        assert error.__cause__ is None
    else:
        async with chat_server(monkeypatch, name) as server:
            server.drop = failure
            server.answer = lambda request: httpx.Response(
                400, json={"error": {"message": "bad request"}}
            )
            error = await _error(_PROVIDERS[name](), mode)
    assert error.retryable is (failure != "client_error")
    assert error.status_code == (400 if failure == "client_error" else None)


@pytest.mark.parametrize(
    "exc",
    [
        httpx.ConnectError(_REFUSED),
        httpx.ReadTimeout("timed out"),
        httpx2.RemoteProtocolError("peer closed connection"),
        ConnectionResetError(104, "Connection reset by peer"),
        TimeoutError(),
    ],
    ids=["httpx-connect", "httpx-timeout", "httpx2-protocol", "socket-reset", "timeout"],
)
def test_a_transport_failure_is_recognised_through_its_cause(exc: Exception) -> None:
    wrapped = RuntimeError("Connection error.")
    wrapped.__cause__ = exc

    assert is_transport_failure(exc) is True
    assert is_transport_failure(wrapped) is True


def test_an_error_that_is_not_a_transport_failure_is_not_one() -> None:
    context_only = ValueError("bad arguments")
    context_only.__context__ = httpx.ConnectError(_REFUSED)

    assert is_transport_failure(ValueError("bad arguments")) is False
    # Only what an error was raised *from* is its cause: one merely raised
    # while handling a transport failure is not that failure.
    assert is_transport_failure(context_only) is False
