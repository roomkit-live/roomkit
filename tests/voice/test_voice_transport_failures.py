"""A voice provider's HTTP call that gets no answer raises httpx2's error.

The REST TTS and STT providers catch no transport error of their client: a
connection refused or a read that timed out reaches the caller as the error of
the package the client runs on, httpx2 since RMK-2376 (httpx's before). So
does the status error of the calls that raise their response's: Grok's
renders, Rime's and Fluxions' voice lists (Fluxions' render is pinned in
``test_fluxions_tts.py``). Fish Audio, Voxtral and Azure Speech turn a status
into their own error class, pinned in their own files.

Each provider runs here as an integrator runs it: only the client class is
swapped, for one whose transport fails. A provider left on httpx would bypass
the swap and fail some other way.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import httpx2
import pytest

from roomkit.voice.base import AudioChunk
from roomkit.voice.stt.meta import MetaSTTConfig, MetaSTTProvider
from roomkit.voice.stt.voxtral import VoxtralSTTConfig, VoxtralSTTProvider
from roomkit.voice.tts.azure_speech import AzureSpeechTTSConfig, AzureSpeechTTSProvider
from roomkit.voice.tts.fish_audio import FishAudioTTSConfig, FishAudioTTSProvider
from roomkit.voice.tts.fluxions import FluxionsTTSConfig, FluxionsTTSProvider
from roomkit.voice.tts.grok import GrokTTSConfig, GrokTTSProvider
from roomkit.voice.tts.rime import RimeTTSConfig, RimeTTSProvider
from roomkit.voice.tts.voxtral import VoxtralTTSConfig, VoxtralTTSProvider

_CLIP = AudioChunk(data=b"\x00\x00" * 160, sample_rate=16000)

_FAILURES: dict[str, type[httpx2.TransportError]] = {
    "connect-error": httpx2.ConnectError,
    "read-timeout": httpx2.ReadTimeout,
}


async def _drain(chunks: AsyncIterator[Any]) -> None:
    async for _ in chunks:
        pass


# Fluxions renders with a voice id it lists first: the list is answered, so
# the failure is the render's.
_FLUXIONS_VOICES = {"/vui/voices": {"voices": []}, "/vui/v1/voices/mine": {"voices": []}}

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
    "voxtral-tts.synthesize": (
        lambda: VoxtralTTSProvider(VoxtralTTSConfig(api_key="k")),
        lambda p: p.synthesize("Hi."),
        {},
    ),
    "voxtral-tts.list_voices": (
        lambda: VoxtralTTSProvider(VoxtralTTSConfig(api_key="k")),
        lambda p: p.list_voices(),
        {},
    ),
    "fluxions.list_voices": (
        lambda: FluxionsTTSProvider(FluxionsTTSConfig(api_key="k")),
        lambda p: p.list_voices(),
        {},
    ),
    "fluxions.synthesize": (
        lambda: FluxionsTTSProvider(FluxionsTTSConfig(api_key="k")),
        lambda p: p.synthesize("Hi.", voice="u-42"),
        _FLUXIONS_VOICES,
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
    "azure-speech.synthesize": (
        lambda: AzureSpeechTTSProvider(
            AzureSpeechTTSConfig(api_key="k", region="swedencentral", voice="en-US-AvaNeural")
        ),
        lambda p: p.synthesize("Hi."),
        {},
    ),
    "rime.list_voices": (
        lambda: RimeTTSProvider(RimeTTSConfig(api_key="k")),
        lambda p: p.list_voices(),
        {},
    ),
    "voxtral-stt.transcribe": (
        lambda: VoxtralSTTProvider(VoxtralSTTConfig(api_key="k")),
        lambda p: p.transcribe(_CLIP),
        {},
    ),
    "meta-stt.transcribe": (
        lambda: MetaSTTProvider(MetaSTTConfig(api_key="k")),
        lambda p: p.transcribe(_CLIP),
        {},
    ),
}

# The calls that raise their response's status error.
_RAISE_THE_STATUS = [
    "fluxions.list_voices",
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
