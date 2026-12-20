"""An AI or image provider's request that gets no answer is the provider's own error.

``OpenRouterImageProvider`` turns a request that failed in transport into a
``ProviderError``, retryable only when the request never left (RFC §25.2).
llama.cpp's start reads a health poll with no answer as a server not
listening yet, and polls again until the server answers or exits.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import httpx2
import pytest

from roomkit.classifiers import LlamaCppClassifier
from roomkit.providers.ai.base import ProviderError
from roomkit.providers.llamacpp import LlamaCppAIProvider, LlamaCppConfig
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


_HEALTH_SERVER = """#!{python}
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

polls = Path(__file__).with_name("polls")

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        with polls.open("a") as file:
            print(self.path, file=file)
        if len(polls.read_text().splitlines()) == 1:
            return  # Drop the connection without a response.
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{{"status":"ok"}}')

port = int(sys.argv[sys.argv.index("--port") + 1])
HTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""


@pytest.mark.parametrize("case", ["llamacpp", "llamacpp-classifier"])
async def test_a_health_poll_without_an_answer_is_polled_again(case: str, tmp_path: Path) -> None:
    pytest.importorskip("roomkit_providers")
    server = tmp_path / "llama-server"
    server.write_text(_HEALTH_SERVER.format(python=sys.executable))
    server.chmod(0o755)
    build = LlamaCppAIProvider if case == "llamacpp" else LlamaCppClassifier
    provider = build(LlamaCppConfig(model=LLAMA_MODEL, binary=str(server), startup_timeout=5))
    try:
        await provider.start()
    finally:
        await provider.close()

    assert (tmp_path / "polls").read_text().splitlines() == ["/health", "/health"]
