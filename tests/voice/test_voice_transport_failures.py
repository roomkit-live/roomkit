"""Check transport failures for providers still using Python HTTP clients.

The native speech providers exercise HTTP errors and timeouts on loopback
in roomkit-providers.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import httpx2
import pytest

from roomkit.voice.tts.fish_audio import FishAudioTTSConfig, FishAudioTTSProvider
from roomkit.voice.tts.grok import GrokTTSConfig, GrokTTSProvider
from roomkit.voice.tts.rime import RimeTTSConfig, RimeTTSProvider

_FAILURES: dict[str, type[httpx2.TransportError]] = {
    "connect-error": httpx2.ConnectError,
    "read-timeout": httpx2.ReadTimeout,
}


async def _drain(chunks: AsyncIterator[Any]) -> None:
    async for _ in chunks:
        pass


# Each call: the provider, the call, and the requests answered before the
# failing one (path -> JSON body).
_Call = tuple[Callable[[], Any], Callable[[Any], Awaitable[Any]], dict[str, Any]]
_CALLS: dict[str, _Call] = {
    "fish-audio.synthesize": (
        lambda: FishAudioTTSProvider(FishAudioTTSConfig(api_key="k")),
        lambda p: p.synthesize("Hi."),
        {},
    ),
    "fish-audio.list_voices": (
        lambda: FishAudioTTSProvider(FishAudioTTSConfig(api_key="k")),
        lambda p: p.list_voices(),
        {},
    ),
    "grok.synthesize": (
        lambda: GrokTTSProvider(GrokTTSConfig(api_key="k")),
        lambda p: p.synthesize("Hi."),
        {},
    ),
    "grok.synthesize_stream": (
        lambda: GrokTTSProvider(GrokTTSConfig(api_key="k")),
        lambda p: _drain(p.synthesize_stream("Hi.")),
        {},
    ),
    "rime.list_voices": (
        lambda: RimeTTSProvider(RimeTTSConfig(api_key="k")),
        lambda p: p.list_voices(),
        {},
    ),
}

# The calls that raise their response's status error.
_RAISE_THE_STATUS = [
    "grok.synthesize",
    "grok.synthesize_stream",
    "rime.list_voices",
]


def _client_answering(
    monkeypatch: pytest.MonkeyPatch,
    answered: dict[str, Any],
    otherwise: Callable[[httpx2.Request], httpx2.Response],
) -> list[str]:
    """Swap httpx2's async client for one whose transport answers *answered*
    and hands every other request to *otherwise*; returns the paths asked."""
    paths: list[str] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        paths.append(request.url.path)
        if request.url.path in answered:
            return httpx2.Response(200, json=answered[request.url.path])
        return otherwise(request)

    class Answering(httpx2.AsyncClient):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(transport=httpx2.MockTransport(handle), **kwargs)

    monkeypatch.setattr(httpx2, "AsyncClient", Answering)
    return paths


async def _run(case: str) -> None:
    build, call, _ = _CALLS[case]
    provider = build()
    try:
        await call(provider)
    finally:
        await provider.close()


@pytest.mark.parametrize("failure", list(_FAILURES))
@pytest.mark.parametrize("case", list(_CALLS))
async def test_a_call_without_an_answer_raises_httpx2s_error(
    case: str, failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = _FAILURES[failure]

    def fail(request: httpx2.Request) -> httpx2.Response:
        raise error(failure, request=request)

    paths = _client_answering(monkeypatch, _CALLS[case][2], fail)

    with pytest.raises(error, match=failure):
        await _run(case)

    assert paths


@pytest.mark.parametrize("case", _RAISE_THE_STATUS)
async def test_a_refused_call_raises_httpx2s_status_error(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _client_answering(
        monkeypatch, _CALLS[case][2], lambda request: httpx2.Response(500, json={"error": "no"})
    )

    with pytest.raises(httpx2.HTTPStatusError) as raised:
        await _run(case)

    assert raised.value.response.status_code == 500
