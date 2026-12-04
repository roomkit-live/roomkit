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
and the client it builds on first use opened.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from roomkit.providers.ai.base import AIContext, AIMessage
from roomkit.providers.openai.ai import OpenAIAIProvider
from roomkit.providers.openai.config import OpenAIConfig
from roomkit.providers.openrouter import OpenRouterImageConfig, OpenRouterImageProvider
from roomkit.providers.twilio import TwilioConfig, TwilioSMSProvider
from tests.ai_image_providers import AI_IMAGE_PROVIDERS
from tests.conftest import make_event
from tests.environment_proxies import set_proxy_environment, vendor_and_proxy
from tests.messaging_providers import MESSAGING_PROVIDERS, NUMBER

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


# A provider driven through its public API, the request line the vendor must
# see, and the body the vendor (and the proxy) answers.
_REQUESTS: dict[str, tuple[Callable[[str], Awaitable[None]], str, bytes]] = {
    "openai": (_openai_generates, "POST /v1/chat/completions", _COMPLETION),
    "twilio-sms": (_twilio_sends, "POST /2010-04-01/Accounts/AC1/Messages.json", _COMPLETION),
    "openrouter-image": (_openrouter_draws, "POST /images", _IMAGE),
}


@pytest.mark.parametrize("no_proxy", list(_NO_PROXY.values()), ids=list(_NO_PROXY))
@pytest.mark.parametrize("case", list(_REQUESTS))
async def test_an_address_in_a_no_proxy_range_is_reached_directly(
    case: str, no_proxy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    drive, request_line, body = _REQUESTS[case]
    async with vendor_and_proxy(body) as (vendor, proxy):
        set_proxy_environment(monkeypatch, all_proxy=proxy.url, no_proxy=no_proxy)
        await drive(vendor.url)

    assert proxy.requests == []
    assert vendor.requests == [request_line]


async def _built_and_opened(case: str) -> Any:
    """The provider of *case*, its client opened: a messaging provider builds
    it when it is built."""
    if case in MESSAGING_PROVIDERS:
        return MESSAGING_PROVIDERS[case]()
    return await AI_IMAGE_PROVIDERS[case]()


@pytest.mark.parametrize("case", [*MESSAGING_PROVIDERS, *AI_IMAGE_PROVIDERS])
async def test_a_provider_builds_under_an_ipv6_range_in_no_proxy(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_proxy_environment(monkeypatch, no_proxy="fd00::/8")

    provider = await _built_and_opened(case)

    await provider.close()
