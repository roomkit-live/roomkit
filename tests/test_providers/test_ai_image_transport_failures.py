"""An AI or image provider's request that gets no answer is the provider's own error.

``OpenRouterImageProvider`` turns a request that failed in transport into a
``ProviderError``, retryable only when the request never left (RFC §25.2).
llama.cpp's start reads a health poll with no answer as a server not
listening yet, and polls again until the server answers or exits. Each
catches the errors of the package its client runs on, httpx2 (RMK-2376).
With an ``except`` left on httpx, OpenRouter's catch-all would still raise a
``ProviderError``, but one never retryable, a request that never left
included; llama.cpp's start would end at the first poll without an answer.

The Gemini classes catch no error of their HTTP client themselves.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx2
import pytest

from roomkit.classifiers import ClassifierError, LlamaCppClassifier
from roomkit.providers.ai.base import ProviderError
from roomkit.providers.llamacpp import LlamaCppAIProvider, LlamaCppConfig
from roomkit.providers.llamacpp import server as llama_server
from roomkit.providers.openrouter import OpenRouterImageConfig, OpenRouterImageProvider
from tests.ai_image_providers import LLAMA_MODEL

# Each failure, and whether the request never left: a connection that failed,
# or none free in the pool, never carried it, so the vendor ran nothing.
_FAILURES: dict[str, tuple[Callable[[httpx2.Request], Exception], bool]] = {
    "connect-error": (lambda request: httpx2.ConnectError("refused", request=request), True),
    "pool-timeout": (lambda request: httpx2.PoolTimeout("none free", request=request), True),
    "read-timeout": (lambda request: httpx2.ReadTimeout("slow", request=request), False),
    "dropped": (lambda request: httpx2.RemoteProtocolError("dropped", request=request), False),
}


def _failing(failure: str, requests: list[str]) -> httpx2.MockTransport:
    error_for = _FAILURES[failure][0]

    def fail(request: httpx2.Request) -> httpx2.Response:
        requests.append(request.url.path)
        raise error_for(request)

    return httpx2.MockTransport(fail)


@pytest.mark.parametrize("failure", list(_FAILURES))
async def test_an_image_request_without_an_answer_is_a_provider_error(failure: str) -> None:
    requests: list[str] = []
    provider = OpenRouterImageProvider(
        OpenRouterImageConfig(api_key="k", model="m"), transport=_failing(failure, requests)
    )
    try:
        with pytest.raises(ProviderError) as caught:
            await provider.generate("an origami fox")
    finally:
        await provider.close()

    assert requests == ["/api/v1/images"]
    assert caught.value.retryable is _FAILURES[failure][1]
    assert caught.value.provider == "openrouter"


# A llama-server that answers nothing, then exits.
_EXITS_SOON = "#!/bin/sh\nsleep 0.02\nexit 1\n"

_STARTS: dict[str, tuple[Callable[[LlamaCppConfig], Any], type[Exception]]] = {
    "llamacpp": (LlamaCppAIProvider, ProviderError),
    "llamacpp-classifier": (LlamaCppClassifier, ClassifierError),
}


@pytest.mark.parametrize("failure", ["read-timeout", "connect-error"])
@pytest.mark.parametrize("case", list(_STARTS))
async def test_a_health_poll_without_an_answer_is_polled_again(
    case: str, failure: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = tmp_path / "llama-server"
    server.write_text(_EXITS_SOON)
    server.chmod(0o755)
    build, error = _STARTS[case]
    provider = build(LlamaCppConfig(model=LLAMA_MODEL, binary=str(server)))
    polls: list[str] = []

    class Failing(httpx2.AsyncClient):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(transport=_failing(failure, polls), **kwargs)

    monkeypatch.setattr(httpx2, "AsyncClient", Failing)
    monkeypatch.setattr(llama_server, "_HEALTH_POLL_S", 0.001)
    try:
        with pytest.raises(error, match="llama-server exited with code 1"):
            await provider.start()
    finally:
        await provider.close()

    assert polls
    assert set(polls) == {"/health"}
