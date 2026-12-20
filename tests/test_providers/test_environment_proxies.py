"""A provider reads the proxy environment as a host behind a proxy writes it (RMK-2376).

Such a host names its proxy in ``ALL_PROXY`` (or ``HTTPS_PROXY``) and lists in
``NO_PROXY`` what it reaches directly, ranges included (``10.0.0.0/8``,
``fd00::/8``). A request to an address in one of those ranges must go
direct: through the proxy, it fails or leaves the network it was meant to
stay in. httpx2 reads a range from 2.14 on; 2.13 read ``127.0.0.0/8`` as the
one address 127.0.0.0, and sent a request for 127.0.0.2 to the proxy.

Each case drives one request through the provider's public API against the
fake vendor and the fake proxy of :mod:`tests.environment_proxies`.

httpx 0.28 refuses an IPv6 range outright: a client built on it under
``NO_PROXY=fd00::/8`` raises ``InvalidURL: Invalid port: ':'``, a proxy set or
not. Each provider whose client RoomKit builds on httpx2 is built under one,
and the client it builds on first use opened: the voice providers, the SSE
source and the WebSocket avatar with them.

A proxy variable the client cannot read is refused when the client is built,
in words that repeat the piece of the URL refused, which can be a password's
(RMK-2384). Each place an HTTP client is built, by RoomKit or by the SDK a
class is built on, is reached under one and refused without it; PolarGrid's
SDK builds one for every request.
"""

from __future__ import annotations

import base64
import json
import logging
import sys
import tempfile
import traceback
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import httpx2
import pytest

from roomkit.classifiers import JevClassifier, OpenAIClassifier, SystemOneClassifier
from roomkit.models.delivery import InboundMessage, InboundResult
from roomkit.providers.ai.base import AIContext, AIMessage, ProviderError
from roomkit.providers.anthropic import AnthropicAIProvider, AnthropicConfig
from roomkit.providers.azure import (
    AzureAIConfig,
    AzureAIProvider,
    AzureImageConfig,
    AzureImageProvider,
)
from roomkit.providers.elevenlabs import ElevenLabsRealtimeConfig, ElevenLabsRealtimeProvider
from roomkit.providers.gemini import GeminiAIProvider, GeminiConfig, GeminiLiveProvider
from roomkit.providers.llamacpp import LlamaCppAIProvider, LlamaCppConfig
from roomkit.providers.llamacpp import binary as llama_binary
from roomkit.providers.llamacpp import server as llama_server
from roomkit.providers.messenger import FacebookMessengerProvider, MessengerConfig
from roomkit.providers.meta import MetaImageConfig, MetaImageProvider
from roomkit.providers.mistral import MistralAIProvider, MistralConfig
from roomkit.providers.ollama import OllamaAIProvider, OllamaConfig
from roomkit.providers.openai import OpenAIImageConfig, OpenAIImageProvider
from roomkit.providers.openai.ai import OpenAIAIProvider
from roomkit.providers.openai.config import OpenAIConfig
from roomkit.providers.openrouter import (
    OpenRouterAIProvider,
    OpenRouterConfig,
    OpenRouterImageConfig,
    OpenRouterImageProvider,
)
from roomkit.providers.polargrid import PolarGridAIProvider, PolarGridConfig
from roomkit.providers.telegram import TelegramBotProvider, TelegramConfig
from roomkit.providers.telnyx import TelnyxRCSConfig, TelnyxRCSProvider
from roomkit.providers.twilio import (
    TwilioConfig,
    TwilioRCSConfig,
    TwilioRCSProvider,
    TwilioSMSProvider,
)
from roomkit.providers.xai import XAIImageConfig, XAIImageProvider
from roomkit.sources.sse import SSESource
from roomkit.tools import MCPToolProvider
from roomkit.video.vision import OpenAIVisionConfig, OpenAIVisionProvider
from roomkit.voice.base import AudioChunk, VoiceSession, VoiceSessionState
from roomkit.voice.stt import DeepgramConfig, DeepgramSTTProvider
from roomkit.voice.tts import ElevenLabsConfig, ElevenLabsTTSProvider
from roomkit.voice.tts.grok import GrokTTSConfig, GrokTTSProvider
from tests.ai_image_providers import AI_IMAGE_PROVIDERS, LLAMA_MODEL, llama_config
from tests.conftest import make_event
from tests.environment_proxies import (
    PROXY_HOST,
    loopback_server,
    set_proxy_environment,
    vendor_and_proxy,
)
from tests.messaging_providers import MESSAGING_PROVIDERS, NUMBER
from tests.voice_video_source_providers import VOICE_VIDEO_SOURCE_PROVIDERS

# A range holding the vendor's address, alone and beside an IPv6 range, as a
# host's list holds both. httpx 0.28 reads the first as the one address
# 127.0.0.0, so the request went to the proxy, and refuses the second outright.
_NO_PROXY = {"ipv4-range": "127.0.0.0/8", "beside-an-ipv6-range": "127.0.0.0/8,fd00::/8"}

_COMPLETION = json.dumps(
    {
        "id": "c1",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
    }
).encode()

_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
    "YPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)
_IMAGE = json.dumps(
    {"created": 0, "data": [{"b64_json": base64.b64encode(_PNG).decode()}]}
).encode()

_MODELS = json.dumps({"models": [{"name": "models/gemini-x", "displayName": "X"}]}).encode()

_EVENT = b'data: {"sender_id": "u1", "text": "hi"}\n\n'

_PCM = b"\x00\x01" * 8


async def _openai_generates(vendor: str) -> None:
    provider = OpenAIAIProvider(OpenAIConfig(api_key="k", model="m", base_url=f"{vendor}/v1"))
    try:
        await provider.generate(AIContext(messages=[AIMessage(role="user", content="hi")]))
    finally:
        await provider.close()


async def _telegram_sends(vendor: str) -> None:
    pytest.importorskip("roomkit_providers")
    provider = TelegramBotProvider(TelegramConfig(bot_token="t", api_base_url=vendor))
    try:
        result = await provider.send(make_event(body="hi"), to="123")
    finally:
        await provider.close()
    assert result.success, result.error


async def _messenger_sends(vendor: str) -> None:
    pytest.importorskip("roomkit_providers")
    config = MessengerConfig(page_access_token="t", api_base_url=vendor)
    provider = FacebookMessengerProvider(config)
    try:
        result = await provider.send(make_event(body="hi"), to="psid")
    finally:
        await provider.close()
    assert result.success, result.error


async def _twilio_sends(vendor: str) -> None:
    pytest.importorskip("roomkit_providers")
    config = TwilioConfig(
        account_sid="AC1", auth_token="t", from_number=NUMBER, api_base_url=vendor
    )
    provider = TwilioSMSProvider(config)
    try:
        result = await provider.send(make_event(body="hi"), to=NUMBER)
    finally:
        await provider.close()
    assert result.success, result.error


async def _twilio_rcs_sends(vendor: str) -> None:
    pytest.importorskip("roomkit_providers")
    config = TwilioRCSConfig(
        account_sid="AC1", auth_token="t", messaging_service_sid="MG1", api_base_url=vendor
    )
    await _rcs_send(TwilioRCSProvider(config))


async def _telnyx_rcs_sends(vendor: str) -> None:
    pytest.importorskip("roomkit_providers")
    config = TelnyxRCSConfig(api_key="k", agent_id="agent", api_base_url=vendor)
    await _rcs_send(TelnyxRCSProvider(config))


async def _rcs_send(provider: TwilioRCSProvider | TelnyxRCSProvider) -> None:
    try:
        result = await provider.send(make_event(body="hi"), to=NUMBER)
    finally:
        await provider.close()
    assert result.success, result.error


async def _openrouter_draws(vendor: str) -> None:
    provider = OpenRouterImageProvider(
        OpenRouterImageConfig(api_key="k", model="m", base_url=vendor)
    )
    try:
        [image] = await provider.generate("an origami fox")
    finally:
        await provider.close()
    assert image.decoded() == _PNG


async def _gemini_lists_models(vendor: str) -> None:
    # GeminiConfig names no endpoint: the SDK's own variable does. Every
    # Gemini class builds its client the same way (build_genai_client).
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("GOOGLE_GEMINI_BASE_URL", f"{vendor}/")
        provider = GeminiAIProvider(GeminiConfig(api_key="k"))
        try:
            models = await provider.list_models()
        finally:
            await provider.close()
    assert [model.id for model in models] == ["gemini-x"]


async def _sse_receives(vendor: str) -> None:
    received: list[InboundMessage] = []

    async def emit(message: InboundMessage) -> InboundResult:
        received.append(message)
        return InboundResult()

    # The server closes the stream after its one event: start() returns.
    await SSESource(f"{vendor}/events", channel_id="sse").start(emit)
    assert [message.content.body for message in received] == ["hi"]


async def _grok_synthesizes(vendor: str) -> None:
    provider = GrokTTSProvider(GrokTTSConfig(api_key="k", base_url=vendor))
    try:
        content = await provider.synthesize("hi")
    finally:
        await provider.close()
    assert content.url == f"data:audio/pcm;base64,{base64.b64encode(_PCM).decode()}"


# A provider driven through its public API, the request line the vendor must
# see, and the body the vendor (and the proxy) answers.
_REQUESTS: dict[str, tuple[Callable[[str], Awaitable[None]], str, bytes]] = {
    "telegram": (
        _telegram_sends,
        "POST /bott/sendMessage",
        b'{"ok":true,"result":{"message_id":7}}',
    ),
    "messenger": (_messenger_sends, "POST /v21.0/me/messages", b'{"message_id":"mid"}'),
    "openai": (_openai_generates, "POST /v1/chat/completions", _COMPLETION),
    "twilio-rcs": (_twilio_rcs_sends, "POST /2010-04-01/Accounts/AC1/Messages.json", _COMPLETION),
    "telnyx-rcs": (_telnyx_rcs_sends, "POST /v2/messages", _COMPLETION),
    "twilio-sms": (_twilio_sends, "POST /2010-04-01/Accounts/AC1/Messages.json", _COMPLETION),
    "openrouter-image": (_openrouter_draws, "POST /images", _IMAGE),
    "gemini": (_gemini_lists_models, "GET /v1beta/models", _MODELS),
    "sse": (_sse_receives, "GET /events", _EVENT),
    "grok-tts": (_grok_synthesizes, "POST /tts", _PCM),
}

# The content type of a body other than JSON.
_CONTENT_TYPES = {"sse": "text/event-stream", "grok-tts": "audio/pcm"}


@pytest.mark.parametrize("no_proxy", list(_NO_PROXY.values()), ids=list(_NO_PROXY))
@pytest.mark.parametrize("case", list(_REQUESTS))
async def test_an_address_in_a_no_proxy_range_is_reached_directly(
    case: str, no_proxy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    drive, request_line, body = _REQUESTS[case]
    content_type = _CONTENT_TYPES.get(case, "application/json")
    async with vendor_and_proxy(body, content_type) as (vendor, proxy):
        set_proxy_environment(monkeypatch, all_proxy=proxy.url, no_proxy=no_proxy)
        await drive(vendor.url)

    assert proxy.requests == []
    assert vendor.requests == [request_line]


# A stand-in llama-server: answers every request 200 on the port it is given.
_LLAMA_SERVER = """\
#!{python} -IS
import socket, sys
port = int(sys.argv[sys.argv.index("--port") + 1])
with socket.create_server(("127.0.0.1", port)) as server:
    while True:
        connection, _ = server.accept()
        with connection:
            connection.recv(65536)
            connection.sendall(b"HTTP/1.1 200 OK\\r\\nContent-Length: 0\\r\\n\\r\\n")
"""


@pytest.mark.parametrize("no_proxy", list(_NO_PROXY.values()), ids=list(_NO_PROXY))
async def test_llama_cpp_polls_its_own_server_directly(
    no_proxy: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """llama.cpp's server listens on 127.0.0.1: its health is polled there,
    not through the proxy, which would answer for it."""
    server = tmp_path / "llama-server"
    server.write_text(_LLAMA_SERVER.format(python=sys.executable))
    server.chmod(0o755)
    monkeypatch.setattr(llama_server, "_HEALTH_POLL_S", 0.001)
    provider = LlamaCppAIProvider(LlamaCppConfig(model=LLAMA_MODEL, binary=str(server)))
    async with loopback_server(PROXY_HOST, b"{}") as proxy:
        set_proxy_environment(monkeypatch, all_proxy=proxy.url, no_proxy=no_proxy)
        try:
            await provider.start()
        finally:
            await provider.close()

    assert proxy.requests == []


async def _built(provider: Any) -> Any:
    return provider


async def _first_use(provider: Any) -> Any:
    provider._get_client()  # noqa: SLF001
    return provider


async def _mcp_connects(transport: str) -> Any:
    async with MCPToolProvider.from_url("https://mcp.example/mcp", transport=transport) as mcp:
        return mcp


async def _elevenlabs_lists_voices() -> Any:
    provider = ElevenLabsRealtimeProvider(ElevenLabsRealtimeConfig(api_key="k", agent_id="a"))
    await provider.list_voices()
    return provider


async def _elevenlabs_connects() -> Any:
    provider = ElevenLabsRealtimeProvider(ElevenLabsRealtimeConfig(api_key="k", agent_id="a"))
    session = VoiceSession(
        id="s", room_id="r", participant_id="p", channel_id="v", state=VoiceSessionState.CONNECTING
    )
    await provider.connect(session)
    return provider


async def _ollama_built_on_its_first_import() -> Any:
    """Built while the SDK is not imported yet, as a process's first Ollama
    provider is: the SDK builds a client of its own when imported."""
    with pytest.MonkeyPatch.context() as patch:
        patch.delitem(sys.modules, "ollama", raising=False)
        return OllamaAIProvider(OllamaConfig(model="m"))


async def _deepgram_built() -> Any:
    pytest.importorskip("deepgram", reason="roomkit[deepgram] is not installed")
    return DeepgramSTTProvider(DeepgramConfig(api_key="k"))


async def _llama_cpp_downloads_its_build() -> Any:
    """Unreached through the providers, which build their client first."""
    with tempfile.TemporaryDirectory() as cache:
        return llama_binary.resolve_binary(binary=None, variant="linux-x64-cpu", cache_dir=cache)


# The other classes that build an HTTP client, each through the SDK it is
# built on but for llama.cpp's download of its build: one per place a client
# is built. The OpenAI derivatives that build none of their own (DeepSeek,
# vLLM, xAI's and Meta's chat...) build OpenAIAIProvider's. Walked only
# under a proxy the client refuses: none is built, so none is closed.
_SDK_CLIENTS: dict[str, Callable[[], Awaitable[Any]]] = {
    "openai": lambda: _built(OpenAIAIProvider(OpenAIConfig(api_key="k", model="m"))),
    "azure": lambda: _built(
        AzureAIProvider(AzureAIConfig(api_key="k", azure_endpoint="https://az.example", model="d"))
    ),
    "openrouter": lambda: _built(OpenRouterAIProvider(OpenRouterConfig(api_key="k", model="v/m"))),
    "openai-image": lambda: _built(OpenAIImageProvider(OpenAIImageConfig(api_key="k", model="m"))),
    "azure-image": lambda: _built(
        AzureImageProvider(
            AzureImageConfig(api_key="k", azure_endpoint="https://az.example", model="d")
        )
    ),
    "meta-image": lambda: _built(MetaImageProvider(MetaImageConfig(api_key="k"))),
    "xai-image": lambda: _built(XAIImageProvider(XAIImageConfig(api_key="k"))),
    "openai-vision": lambda: _first_use(OpenAIVisionProvider(OpenAIVisionConfig(api_key="k"))),
    "openai-classifier": lambda: _built(OpenAIClassifier("k")),
    "anthropic": lambda: _built(AnthropicAIProvider(AnthropicConfig(api_key="k", model="m"))),
    "mistral": lambda: _built(MistralAIProvider(MistralConfig(api_key="k"))),
    "mcp-streamable-http": lambda: _mcp_connects("streamable_http"),
    "mcp-sse": lambda: _mcp_connects("sse"),
    "jev-classifier": lambda: _built(JevClassifier("k")),
    "system-one-classifier": lambda: _built(SystemOneClassifier("https://s1.example", model="m")),
    "ollama": _ollama_built_on_its_first_import,
    "gemini-live": lambda: _built(GeminiLiveProvider(api_key="k")),
    "elevenlabs-tts": lambda: _first_use(ElevenLabsTTSProvider(ElevenLabsConfig(api_key="k"))),
    "elevenlabs-realtime": _elevenlabs_lists_voices,
    "elevenlabs-realtime-connect": _elevenlabs_connects,
    "deepgram-stt": _deepgram_built,
    "llamacpp-download": _llama_cpp_downloads_its_build,
}


async def _built_and_opened(case: str) -> Any:
    """The provider of *case*, its client opened: a messaging provider builds
    it when it is built."""
    if case in MESSAGING_PROVIDERS:
        pytest.importorskip("roomkit_providers")
        return MESSAGING_PROVIDERS[case]()
    if case in AI_IMAGE_PROVIDERS:
        return await AI_IMAGE_PROVIDERS[case]()
    if case in _SDK_CLIENTS:
        return await _SDK_CLIENTS[case]()
    return await VOICE_VIDEO_SOURCE_PROVIDERS[case]()


@pytest.mark.parametrize(
    "case", [*MESSAGING_PROVIDERS, *AI_IMAGE_PROVIDERS, *VOICE_VIDEO_SOURCE_PROVIDERS]
)
async def test_a_provider_builds_under_an_ipv6_range_in_no_proxy(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_proxy_environment(monkeypatch, no_proxy="fd00::/8")

    provider = await _built_and_opened(case)

    await provider.close()


# A proxy variable the client cannot read, and how it is refused. "s3c" is
# the password's head.
_UNREADABLE_PROXIES: dict[str, tuple[str, str, str, tuple[type[Exception], ...]]] = {
    # An unencoded "/" in the password cuts the authority, and its head
    # reads as the port. Written with no host (http://user:s3cret), the
    # whole password does: the same refusal, by the same parser.
    "password-cut": (
        "HTTPS_PROXY",
        "http://user:s3cr/et@proxy.example:8080",
        "Invalid port: '***'",
        (httpx2.InvalidURL, httpx.InvalidURL),
    ),
    # A scheme httpx refuses, named with the URL, where a "/" in the user
    # leaves the password out of what httpx masks.
    "refused-scheme": (
        "ALL_PROXY",
        "socks4://us/er:s3cret@proxy.example:1080",
        "Unknown scheme for proxy URL URL('socks4://proxy.example:1080')",
        (ValueError,),
    ),
}

# Classes that build their client where another case's class does: the
# Gemini classes where GeminiAIProvider does, llama.cpp's classifier where
# LlamaCppAIProvider does.
_SAME_BUILD = {
    "gemini-image",
    "gemini-vertex",
    "gemini-classifier",
    "gemini-tts",
    "gemini-voice-library",
    "gemini-stt",
    "gemini-transcribe",
    "gemini-vision",
    "llamacpp-classifier",
}

# Each place a client is built under a password cut short; each refusal the
# masking reads, at one of them.
_REFUSALS = [
    *(
        (case, "password-cut")
        for case in (
            *MESSAGING_PROVIDERS,
            *AI_IMAGE_PROVIDERS,
            *VOICE_VIDEO_SOURCE_PROVIDERS,
            *_SDK_CLIENTS,
        )
        if case not in _SAME_BUILD
    ),
    ("webhook-http", "refused-scheme"),
]


def _chained(exc: BaseException | None) -> Iterator[BaseException]:
    """*exc*, and each exception its ``__cause__`` and ``__context__`` hold,
    which code reading it can reach."""
    if exc is None:
        return
    yield exc
    yield from _chained(exc.__cause__)
    if exc.__context__ is not exc.__cause__:
        yield from _chained(exc.__context__)


def _assert_no_password(refused: BaseException, caplog: pytest.LogCaptureFixture) -> None:
    assert "s3c" not in "".join(traceback.format_exception(refused))
    assert not [exc for exc in _chained(refused) if "s3c" in str(exc)]
    assert "s3c" not in caplog.text


# anthropic's client, half built when its proxy is refused, fails in its own
# __del__ (``is_closed`` reads a state httpx2 had not set yet), which Python
# prints as an exception ignored: the SDK's, with nothing of the proxy in it.
_HALF_BUILT_CLIENT_FAILS_TO_DELETE = pytest.mark.filterwarnings(
    "ignore:Exception ignored (in|while calling deallocator).*AsyncHttpxClientWrapper\\.__del__"
    ":pytest.PytestUnraisableExceptionWarning"
)


# The ElevenLabs SDK's conversation module, imported by connect(), imports
# websockets' legacy client, which websockets deprecates.
_SDK_READS_A_DEPRECATED_NAME = pytest.mark.filterwarnings(
    "ignore:websockets.legacy is deprecated:DeprecationWarning",
    "ignore:websockets.WebSocketClientProtocol is deprecated:DeprecationWarning",
)
_CASE_MARKS = {
    "anthropic": _HALF_BUILT_CLIENT_FAILS_TO_DELETE,
    "elevenlabs-realtime-connect": _SDK_READS_A_DEPRECATED_NAME,
}


@pytest.mark.parametrize(
    ("case", "proxy"),
    [pytest.param(case, proxy, marks=_CASE_MARKS.get(case, ())) for case, proxy in _REFUSALS],
)
async def test_an_unreadable_proxy_is_refused_without_its_password(
    case: str, proxy: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    variable, url, refusal, classes = _UNREADABLE_PROXIES[proxy]
    set_proxy_environment(monkeypatch)
    monkeypatch.setenv(variable, url)
    caplog.set_level(logging.DEBUG)

    with pytest.raises(classes) as refused:
        await _built_and_opened(case)

    # Of its class still, which a caller may catch.
    assert type(refused.value) in classes
    assert str(refused.value) == refusal
    _assert_no_password(refused.value, caplog)
    if case == "webhook-http":
        _assert_sdk_frames_are_clean(refused.value)


def _assert_sdk_frames_are_clean(exc: BaseException) -> None:
    trace = traceback.TracebackException.from_exception(exc, capture_locals=True)
    for frame in trace.stack:
        if "/roomkit/providers/" in frame.filename.replace("\\", "/"):
            assert "s3c" not in repr(frame.locals)


def test_invalid_proxy_does_not_expose_another_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    set_proxy_environment(monkeypatch, all_proxy="http://user:s3cret@proxy.example:8080")
    monkeypatch.setenv("HTTPS_PROXY", "socks4://proxy.invalid:1001")
    with pytest.raises(ValueError, match="Unknown scheme") as refused:
        MESSAGING_PROVIDERS["webhook-http"]()
    _assert_sdk_frames_are_clean(refused.value)


_CONTEXT = AIContext(messages=[AIMessage(role="user", content="hi")])


async def _drained(stream: AsyncIterator[Any]) -> None:
    async for _ in stream:
        pass


async def _one_chunk() -> AsyncIterator[AudioChunk]:
    yield AudioChunk(data=_PCM)


# Places a client is built once its class is: when llama.cpp's server
# starts, for each Deepgram stream, and for each Ollama provider once the
# SDK is imported. Each is reached by a proxy variable that turns unreadable
# after the class was built, a host setting it later.
_LATER_BUILDS: dict[str, tuple[Callable[[], Awaitable[Any]], Callable[[Any], Awaitable[Any]]]] = {
    "llamacpp-start": (
        lambda: _built(LlamaCppAIProvider(llama_config())),
        lambda provider: provider.start(),
    ),
    "deepgram-stream": (
        _deepgram_built,
        lambda provider: _drained(provider.transcribe_stream(_one_chunk())),
    ),
    "ollama-next-provider": (
        lambda: _built(OllamaAIProvider(OllamaConfig(model="m"))),
        lambda _: _built(OllamaAIProvider(OllamaConfig(model="m"))),
    ),
}


@pytest.mark.parametrize("case", list(_LATER_BUILDS))
async def test_a_proxy_unreadable_once_built_is_refused_without_its_password(
    case: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    build, use = _LATER_BUILDS[case]
    variable, url, refusal, classes = _UNREADABLE_PROXIES["password-cut"]
    set_proxy_environment(monkeypatch)
    provider = await build()
    monkeypatch.setenv(variable, url)
    caplog.set_level(logging.DEBUG)

    try:
        with pytest.raises(classes) as refused:
            await use(provider)
    finally:
        await provider.close()

    assert str(refused.value) == refusal
    _assert_no_password(refused.value, caplog)


_POLARGRID_CALLS: dict[str, Callable[[PolarGridAIProvider], Awaitable[Any]]] = {
    "generate": lambda provider: provider.generate(_CONTEXT),
    "stream": lambda provider: _drained(provider.generate_structured_stream(_CONTEXT)),
    "list-models": lambda provider: provider.list_models(),
}


@pytest.mark.parametrize("call", list(_POLARGRID_CALLS))
async def test_polargrid_refuses_an_unreadable_proxy_without_its_password(
    call: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Its SDK builds an HTTP client for every request: each call is refused,
    # in the provider error every SDK failure reads as.
    variable, url, refusal, _ = _UNREADABLE_PROXIES["password-cut"]
    set_proxy_environment(monkeypatch)
    monkeypatch.setenv(variable, url)
    caplog.set_level(logging.DEBUG)
    provider = PolarGridAIProvider(PolarGridConfig(api_key="pg_fake", region="toronto"))

    try:
        with pytest.raises(ProviderError) as refused:
            await _POLARGRID_CALLS[call](provider)
    finally:
        await provider.close()

    assert str(refused.value) == f"polargrid: {refusal}"
    assert isinstance(refused.value.__cause__, httpx.InvalidURL)
    _assert_no_password(refused.value, caplog)
