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
"""

from __future__ import annotations

import base64
import json
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest

from roomkit.models.delivery import InboundMessage, InboundResult
from roomkit.providers.ai.base import AIContext, AIMessage
from roomkit.providers.gemini import GeminiAIProvider, GeminiConfig
from roomkit.providers.llamacpp import LlamaCppAIProvider, LlamaCppConfig
from roomkit.providers.llamacpp import server as llama_server
from roomkit.providers.openai.ai import OpenAIAIProvider
from roomkit.providers.openai.config import OpenAIConfig
from roomkit.providers.openrouter import OpenRouterImageConfig, OpenRouterImageProvider
from roomkit.providers.twilio import TwilioConfig, TwilioSMSProvider
from roomkit.sources.sse import SSESource
from roomkit.voice.tts.grok import GrokTTSConfig, GrokTTSProvider
from tests.ai_image_providers import AI_IMAGE_PROVIDERS, LLAMA_MODEL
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


async def _twilio_sends(vendor: str) -> None:
    config = TwilioConfig(
        account_sid="AC1", auth_token="t", from_number=NUMBER, api_base_url=vendor
    )
    provider = TwilioSMSProvider(config)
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
    "openai": (_openai_generates, "POST /v1/chat/completions", _COMPLETION),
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


async def _built_and_opened(case: str) -> Any:
    """The provider of *case*, its client opened: a messaging provider builds
    it when it is built."""
    if case in MESSAGING_PROVIDERS:
        return MESSAGING_PROVIDERS[case]()
    if case in AI_IMAGE_PROVIDERS:
        return await AI_IMAGE_PROVIDERS[case]()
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
