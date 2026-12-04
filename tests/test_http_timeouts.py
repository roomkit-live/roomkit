"""Every HTTP client outside ``roomkit.providers`` splits connect from read too.

The providers' own clients are covered by
``tests/test_providers/test_http_timeouts.py``; this file walks the sites the
first pass left out (RMK-149): Grok, Voxtral, Azure Speech, Fish Audio and
Fluxions TTS, Voxtral STT, OpenAI and Gemini vision, the WebSocket avatar (three clients),
the SSE source and Gemini TTS/STT. Each
case builds the object with distinctive values and reads back the
``timeout`` its client actually received, so the test fails the day one
passes the float again.

Gemini is read through the real SDK: google-genai flattens a per-request
``Timeout`` to its largest value, so the split only survives on the
httpx2 client RoomKit hands the SDK, and that client is what the SDK's
requests are driven through here. The three Gemini providers of
``roomkit.providers.gemini`` (chat, image, Vertex) sit here with it rather
than in the providers' file, since they share that client (RMK-150).
"""

from __future__ import annotations

import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import httpx2
import pytest

from roomkit.providers.ai.base import AIContext, AIMessage
from roomkit.providers.gemini.ai import GeminiAIProvider
from roomkit.providers.gemini.config import GeminiConfig, GeminiImageConfig
from roomkit.providers.gemini.image import GeminiImageProvider
from roomkit.providers.gemini.sdk import _restore_client_timeout, close_genai_client
from roomkit.providers.gemini.vertex import GeminiVertexConfig, GeminiVertexProvider
from roomkit.sources import sse as sse_module
from roomkit.sources.sse import SSESource
from roomkit.video.avatar.websocket import WebSocketAvatarProvider
from roomkit.video.vision.gemini import GeminiVisionConfig, GeminiVisionProvider
from roomkit.video.vision.openai import OpenAIVisionConfig, OpenAIVisionProvider
from roomkit.voice.stt.gemini import GeminiSTTConfig, GeminiSTTProvider
from roomkit.voice.stt.voxtral import VoxtralSTTConfig, VoxtralSTTProvider
from roomkit.voice.tts.azure_speech import AzureSpeechTTSConfig, AzureSpeechTTSProvider
from roomkit.voice.tts.fish_audio import FishAudioTTSConfig, FishAudioTTSProvider
from roomkit.voice.tts.fluxions import FluxionsTTSConfig, FluxionsTTSProvider
from roomkit.voice.tts.gemini import GeminiTTSConfig, GeminiTTSProvider
from roomkit.voice.tts.grok import GrokTTSConfig, GrokTTSProvider
from roomkit.voice.tts.voxtral import VoxtralTTSConfig, VoxtralTTSProvider
from tests.http_timeout_fakes import RecordingAsyncClient, read_and_close

# Distinctive on purpose: equal values would let a swapped connect/read pass.
TIMEOUT = 42.0
CONNECT = 3.0
_TIMEOUTS: dict[str, float] = {"timeout": TIMEOUT, "connect_timeout": CONNECT}
_AVATAR_URL = "http://avatar.example:8765"
_SSE_URL = "https://stream.example/events"

Builder = Callable[[], Awaitable[Any]]


async def _never_emit(message: Any) -> Any:
    raise AssertionError("the connect is made to fail before any event is read")


# ---------------------------------------------------------------------------
# Builders: one per client construction site outside ``providers/``
# ---------------------------------------------------------------------------


async def _grok_tts() -> Any:
    provider = GrokTTSProvider(GrokTTSConfig(api_key="k", **_TIMEOUTS))
    return await read_and_close(provider._get_client())


async def _voxtral_stt() -> Any:
    provider = VoxtralSTTProvider(VoxtralSTTConfig(api_key="k", **_TIMEOUTS))
    return await read_and_close(provider._http_client())


async def _voxtral_tts() -> Any:
    provider = VoxtralTTSProvider(VoxtralTTSConfig(api_key="k", **_TIMEOUTS))
    return await read_and_close(provider._get_client())


async def _azure_speech_tts() -> Any:
    config = AzureSpeechTTSConfig(api_key="k", region="swedencentral", **_TIMEOUTS)
    return await read_and_close(AzureSpeechTTSProvider(config)._get_client())


async def _fish_audio_tts() -> Any:
    provider = FishAudioTTSProvider(FishAudioTTSConfig(api_key="k", **_TIMEOUTS))
    return await read_and_close(provider._get_client())


async def _fluxions_tts() -> Any:
    provider = FluxionsTTSProvider(FluxionsTTSConfig(api_key="k", **_TIMEOUTS))
    return await read_and_close(provider._get_client())


async def _openai_vision() -> Any:
    """On the installed ``openai`` SDK: its own ``Timeout``, httpx2's in openai 3.x."""
    provider = OpenAIVisionProvider(OpenAIVisionConfig(**_TIMEOUTS))
    try:
        return provider._get_client().timeout
    finally:
        await provider.close()


async def _avatar_start() -> Any:
    """The async client behind ``POST /start``."""
    provider = WebSocketAvatarProvider(_AVATAR_URL, **_TIMEOUTS)
    RecordingAsyncClient.calls.clear()
    with patch("httpx.AsyncClient", RecordingAsyncClient):
        await provider.start(b"png")
        timeout = RecordingAsyncClient.calls[-1]["timeout"]
        await provider.stop()
    return timeout


async def _avatar_sync() -> Any:
    """The sync client kept for the thread-pool calls (idle frame, restart)."""
    provider = WebSocketAvatarProvider(_AVATAR_URL, **_TIMEOUTS)
    with patch("httpx.AsyncClient", RecordingAsyncClient):
        await provider.start(b"png")
        assert provider._http is not None
        timeout = provider._http.timeout
        await provider.stop()
    return timeout


async def _avatar_stop() -> Any:
    """The async client behind ``POST /stop``."""
    provider = WebSocketAvatarProvider(_AVATAR_URL, **_TIMEOUTS)
    with patch("httpx.AsyncClient", RecordingAsyncClient):
        await provider.start(b"png")
        RecordingAsyncClient.calls.clear()
        await provider.stop()
    return RecordingAsyncClient.calls[-1]["timeout"]


async def _sse() -> Any:
    pytest.importorskip("httpx_sse")
    source = SSESource(_SSE_URL, channel_id="sse", **_TIMEOUTS)
    RecordingAsyncClient.calls.clear()
    with (
        patch("httpx.AsyncClient", RecordingAsyncClient),
        patch.object(sse_module, "aconnect_sse", side_effect=RuntimeError("stop here")),
        pytest.raises(RuntimeError, match="stop here"),
    ):
        await source.start(_never_emit)
    return RecordingAsyncClient.calls[-1]["timeout"]


async def _gemini_httpx_timeout(
    provider: GeminiTTSProvider
    | GeminiSTTProvider
    | GeminiVisionProvider
    | GeminiAIProvider
    | GeminiImageProvider,
    client: Any,
) -> Any:
    """The timeout on the httpx2 client *provider* handed the SDK as *client*."""
    http = provider._http
    try:
        # The httpx2 client RoomKit hands the SDK (``HttpOptions.httpx_async_client``);
        # every request the SDK sends without its own timeout inherits it.
        return client._api_client._async_httpx_client.timeout
    finally:
        # The SDK never closes a client it was given; the provider must.
        await provider.close()
        assert http.is_closed
        assert provider._http is None
        assert provider._client is None


async def _gemini_tts() -> Any:
    pytest.importorskip("google.genai")
    provider = GeminiTTSProvider(GeminiTTSConfig(api_key="k", **_TIMEOUTS))
    return await _gemini_httpx_timeout(provider, provider._get_client())


async def _gemini_stt() -> Any:
    pytest.importorskip("google.genai")
    provider = GeminiSTTProvider(GeminiSTTConfig(api_key="k", **_TIMEOUTS))
    return await _gemini_httpx_timeout(provider, provider._get_client())


async def _gemini_vision() -> Any:
    pytest.importorskip("google.genai")
    provider = GeminiVisionProvider(GeminiVisionConfig(api_key="k", **_TIMEOUTS))
    return await _gemini_httpx_timeout(provider, provider._get_client())


# The chat, image and Vertex providers build their client in ``__init__``.


async def _gemini_ai() -> Any:
    pytest.importorskip("google.genai")
    provider = GeminiAIProvider(GeminiConfig(api_key="k", **_TIMEOUTS))
    return await _gemini_httpx_timeout(provider, provider._client)


async def _gemini_image() -> Any:
    pytest.importorskip("google.genai")
    provider = GeminiImageProvider(GeminiImageConfig(api_key="k", **_TIMEOUTS))
    return await _gemini_httpx_timeout(provider, provider._client)


async def _gemini_vertex() -> Any:
    pytest.importorskip("google.genai")
    # No credentials: the SDK resolves the ADC chain on the first request, not here.
    config = GeminiVertexConfig(project="p", location="northamerica-northeast1", **_TIMEOUTS)
    provider = GeminiVertexProvider(config)
    return await _gemini_httpx_timeout(provider, provider._client)


# (builder, expected read budget): the SSE source leaves its read side
# unbounded on purpose, so the stream survives idle periods between events.
CASES: dict[str, tuple[Builder, float | None]] = {
    "grok-tts": (_grok_tts, TIMEOUT),
    "voxtral-stt": (_voxtral_stt, TIMEOUT),
    "voxtral-tts": (_voxtral_tts, TIMEOUT),
    "azure-speech-tts": (_azure_speech_tts, TIMEOUT),
    "fish-audio-tts": (_fish_audio_tts, TIMEOUT),
    "fluxions-tts": (_fluxions_tts, TIMEOUT),
    "openai-vision": (_openai_vision, TIMEOUT),
    "websocket-avatar-start": (_avatar_start, TIMEOUT),
    "websocket-avatar-sync": (_avatar_sync, TIMEOUT),
    "websocket-avatar-stop": (_avatar_stop, TIMEOUT),
    "sse": (_sse, None),
    "gemini-tts": (_gemini_tts, TIMEOUT),
    "gemini-stt": (_gemini_stt, TIMEOUT),
    "gemini-vision": (_gemini_vision, TIMEOUT),
    "gemini-ai": (_gemini_ai, TIMEOUT),
    "gemini-image": (_gemini_image, TIMEOUT),
    "gemini-vertex": (_gemini_vertex, TIMEOUT),
}

# The clients still built on httpx: they take an ``httpx.Timeout``. The
# others run on httpx2 and take httpx2's. Each package takes its own alone:
# httpx2 refuses the other's with ``TypeError``, and httpx builds with httpx2's
# and then fails every request with ``TypeError``; its client then holds the
# whole httpx2 Timeout as its connect, which the checks below catch.
ON_HTTPX = {
    "voxtral-stt",
    "websocket-avatar-start",
    "websocket-avatar-sync",
    "websocket-avatar-stop",
    "sse",
}


# ---------------------------------------------------------------------------
# The property
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", list(CASES))
async def test_client_timeout_splits_connect_from_read(case: str) -> None:
    build, read = CASES[case]
    timeout = await build()

    kind = httpx.Timeout if case in ON_HTTPX else httpx2.Timeout
    assert isinstance(timeout, kind), f"a {type(timeout).__module__} {type(timeout).__name__}"
    assert timeout.connect == CONNECT
    assert timeout.read == read
    assert timeout.write == TIMEOUT
    assert timeout.pool == TIMEOUT


# ---------------------------------------------------------------------------
# The default: the SDKs' own 5 s, on every config and constructor
# ---------------------------------------------------------------------------

# The configs outside providers/; tests/test_providers/test_http_timeouts.py
# holds those of providers/ but Gemini's.
CONFIGS: list[tuple[type[Any], dict[str, Any]]] = [
    (GrokTTSConfig, {"api_key": "k"}),
    (OpenAIVisionConfig, {}),
    (GeminiTTSConfig, {"api_key": "k"}),
    (GeminiSTTConfig, {"api_key": "k"}),
    (GeminiVisionConfig, {"api_key": "k"}),
    (GeminiConfig, {"api_key": "k"}),
    (GeminiImageConfig, {"api_key": "k"}),
    (GeminiVertexConfig, {"project": "p", "location": "l"}),
]


@pytest.mark.parametrize(("config_cls", "kwargs"), CONFIGS, ids=[c.__name__ for c, _ in CONFIGS])
def test_connect_timeout_defaults_to_five_seconds(
    config_cls: type[Any], kwargs: dict[str, Any]
) -> None:
    config = config_cls(**kwargs)

    assert config.connect_timeout == 5.0
    assert config.timeout > config.connect_timeout


def test_constructor_keywords_default_to_five_seconds() -> None:
    assert WebSocketAvatarProvider(_AVATAR_URL)._connect_timeout == 5.0
    assert SSESource(_SSE_URL, channel_id="sse")._connect_timeout == 5.0


# ---------------------------------------------------------------------------
# Gemini, driven through the real SDK down to the httpx2 transport
# ---------------------------------------------------------------------------


class _RecordingTransport:
    """An ``httpx2.AsyncClient`` whose transport records what each request
    carried, for the client RoomKit builds inside ``build_genai_client``."""

    seen: list[dict[str, Any]] = []

    @classmethod
    def client_class(cls) -> type[httpx2.AsyncClient]:
        def handler(request: httpx2.Request) -> httpx2.Response:
            cls.seen.append(dict(request.extensions["timeout"]))
            return httpx2.Response(200, json={}, headers={"content-type": "application/json"})

        class Client(httpx2.AsyncClient):
            def __init__(self, **kwargs: Any) -> None:
                super().__init__(transport=httpx2.MockTransport(handler), **kwargs)

        return Client


class TestGeminiThroughTheSDK:
    """The SDK flattens a per-request timeout and, with aiohttp importable,
    reuses ``async_client_args`` as aiohttp request kwargs. Handing it the
    httpx2 client is what keeps the split on the interactions path and keeps
    the Files API on httpx2 at all; both are asserted at the transport."""

    async def test_interactions_request_carries_the_split(self) -> None:
        pytest.importorskip("google.genai")
        _RecordingTransport.seen.clear()
        provider = GeminiTTSProvider(GeminiTTSConfig(api_key="k", **_TIMEOUTS))
        with patch("httpx2.AsyncClient", _RecordingTransport.client_class()):
            # An empty interaction has no audio; the request went out regardless.
            with pytest.raises(RuntimeError):
                await provider.synthesize("hello")
            await provider.close()

        assert _RecordingTransport.seen == [
            {"connect": CONNECT, "read": TIMEOUT, "write": TIMEOUT, "pool": TIMEOUT}
        ]

    async def test_streamed_request_carries_the_split(self) -> None:
        """The SDK's classic path builds its request with ``timeout=None``,
        which httpx2 reads as no timeout at all; streamed generation is the
        chat providers' turn path. The client's request hook is what puts the
        budget back; see ``build_genai_client``."""
        pytest.importorskip("google.genai")
        _RecordingTransport.seen.clear()
        context = AIContext(messages=[AIMessage(role="user", content="hi")])
        with patch("httpx2.AsyncClient", _RecordingTransport.client_class()):
            provider = GeminiAIProvider(GeminiConfig(api_key="k", **_TIMEOUTS))
            # An empty body streams no chunk; the request went out regardless.
            response = await provider.generate(context)
            await provider.close()

        assert response.content == ""
        assert _RecordingTransport.seen == [
            {"connect": CONNECT, "read": TIMEOUT, "write": TIMEOUT, "pool": TIMEOUT}
        ]

    async def test_classic_non_streamed_request_carries_the_split(self) -> None:
        """Same path without streaming (``models.list``): the SDK still hands
        the client ``timeout=None`` here, so the hook is not a streaming-only
        affair."""
        pytest.importorskip("google.genai")
        _RecordingTransport.seen.clear()
        with patch("httpx2.AsyncClient", _RecordingTransport.client_class()):
            provider = GeminiAIProvider(GeminiConfig(api_key="k", **_TIMEOUTS))
            models = await provider.list_models()
            await provider.close()

        assert models == []
        assert _RecordingTransport.seen == [
            {"connect": CONNECT, "read": TIMEOUT, "write": TIMEOUT, "pool": TIMEOUT}
        ]

    async def test_files_api_upload_keeps_its_read_budget_and_the_client_connect(self) -> None:
        pytest.importorskip("google.genai")
        _RecordingTransport.seen.clear()
        config = GeminiSTTConfig(api_key="k", max_inline_bytes=16, **_TIMEOUTS)
        provider = GeminiSTTProvider(config)
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "meeting.wav"
            wav.write_bytes(b"RIFF" + b"\x00" * 200)
            with patch("httpx2.AsyncClient", _RecordingTransport.client_class()):
                # The fake upload answer carries no upload URL, so the SDK
                # rejects it (a KeyError on google-genai 2.18.0; which error is
                # not the point). The first request of the resumable upload is.
                with pytest.raises(Exception):  # noqa: B017 - see above
                    await provider.transcribe_recording(wav)
                await provider.close()

        # The SDK's classic path takes one flat value per call (milliseconds)
        # and spreads it over the connect too; the hook caps that connect at
        # the client's, and the read budget is the call's own.
        assert _RecordingTransport.seen[:1] == [
            {"connect": CONNECT, "read": TIMEOUT, "write": TIMEOUT, "pool": TIMEOUT}
        ]


@pytest.mark.parametrize("backend", ["httpx2", "httpx", None], ids=["httpx2", "httpx", "unset"])
async def test_the_sdk_s_sync_client_takes_the_split_on_its_own_package(
    backend: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """google-genai builds its sync client itself, from the ``client_args``
    RoomKit hands it, on the package ``GOOGLE_GENAI_HTTP_CLIENT`` names, or
    on the injected async client's (httpx2) when it names none. httpx cannot
    read httpx2's ``Timeout``: under ``httpx`` the client built, and failed
    every request."""
    pytest.importorskip("google.genai")
    if backend is None:
        monkeypatch.delenv("GOOGLE_GENAI_HTTP_CLIENT", raising=False)
    else:
        monkeypatch.setenv("GOOGLE_GENAI_HTTP_CLIENT", backend)
    package = httpx if backend == "httpx" else httpx2

    provider = GeminiAIProvider(GeminiConfig(api_key="k", **_TIMEOUTS))
    try:
        sync = provider._client._api_client._httpx_client
        assert isinstance(sync, package.Client)
        assert sync.timeout == package.Timeout(TIMEOUT, connect=CONNECT)
    finally:
        await provider.close()


class TestRestoreClientTimeout:
    """The request hook, on the three shapes a request reaches it in."""

    @staticmethod
    def _request(timeout: dict[str, float | None]) -> httpx2.Request:
        return httpx2.Request("GET", "https://example.test", extensions={"timeout": timeout})

    @staticmethod
    def _hook() -> Any:
        return _restore_client_timeout(httpx2.Timeout(TIMEOUT, connect=CONNECT))

    async def test_a_request_naming_no_budget_gets_the_clients(self) -> None:
        request = self._request({"connect": None, "read": None, "write": None, "pool": None})

        await self._hook()(request)

        assert request.extensions["timeout"] == {
            "connect": CONNECT,
            "read": TIMEOUT,
            "write": TIMEOUT,
            "pool": TIMEOUT,
        }

    async def test_a_flat_budget_keeps_its_read_and_takes_the_clients_connect(self) -> None:
        request = self._request({"connect": 600.0, "read": 600.0, "write": 600.0, "pool": 600.0})

        await self._hook()(request)

        assert request.extensions["timeout"] == {
            "connect": CONNECT,
            "read": 600.0,
            "write": 600.0,
            "pool": 600.0,
        }

    async def test_a_connect_under_the_ceiling_is_left_alone(self) -> None:
        own = {"connect": 1.0, "read": 30.0, "write": 30.0, "pool": 30.0}
        request = self._request(dict(own))

        await self._hook()(request)

        assert request.extensions["timeout"] == own


async def test_close_genai_client_closes_its_http_client_even_when_the_sdk_close_fails() -> None:
    client = MagicMock()
    client.aio.aclose = AsyncMock(side_effect=RuntimeError("transport already gone"))
    http = httpx2.AsyncClient()

    await close_genai_client(client, http)

    client.aio.aclose.assert_awaited_once()
    assert http.is_closed
