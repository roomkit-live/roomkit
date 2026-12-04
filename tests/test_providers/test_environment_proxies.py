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
not. Each provider whose client RoomKit builds on httpx2 is built under one.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from roomkit.providers.ai.base import AIContext, AIMessage
from roomkit.providers.elasticemail import ElasticEmailConfig, ElasticEmailProvider
from roomkit.providers.http import HTTPProviderConfig, WebhookHTTPProvider
from roomkit.providers.messenger import FacebookMessengerProvider, MessengerConfig
from roomkit.providers.openai.ai import OpenAIAIProvider
from roomkit.providers.openai.config import OpenAIConfig
from roomkit.providers.sendgrid import SendGridConfig, SendGridProvider
from roomkit.providers.sinch import SinchConfig, SinchSMSProvider
from roomkit.providers.telegram import TelegramBotProvider, TelegramConfig
from roomkit.providers.telnyx import (
    TelnyxConfig,
    TelnyxRCSConfig,
    TelnyxRCSProvider,
    TelnyxSMSProvider,
)
from roomkit.providers.twilio import (
    TwilioConfig,
    TwilioRCSConfig,
    TwilioRCSProvider,
    TwilioSMSProvider,
)
from roomkit.providers.voicemeup import VoiceMeUpConfig, VoiceMeUpSMSProvider
from tests.conftest import make_event
from tests.environment_proxies import set_proxy_environment, vendor_and_proxy

# An IPv4 range for the vendor, and an IPv6 one beside it, as a host's list
# holds both: httpx 0.28 refuses the second outright.
_NO_PROXY = "127.0.0.0/8,fd00::/8"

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


_NUMBER = "+15550001111"


async def _openai_generates(vendor: str) -> None:
    provider = OpenAIAIProvider(OpenAIConfig(api_key="k", model="m", base_url=f"{vendor}/v1"))
    try:
        await provider.generate(AIContext(messages=[AIMessage(role="user", content="hi")]))
    finally:
        await provider.close()


async def _twilio_sends(vendor: str) -> None:
    config = TwilioConfig(
        account_sid="AC1", auth_token="t", from_number=_NUMBER, api_base_url=vendor
    )
    provider = TwilioSMSProvider(config)
    try:
        result = await provider.send(make_event(body="hi"), to=_NUMBER)
    finally:
        await provider.close()
    assert result.success, result.error


# A provider driven through its public API, and the request line the vendor
# must see.
_REQUESTS: dict[str, tuple[Callable[[str], Awaitable[None]], str]] = {
    "openai": (_openai_generates, "POST /v1/chat/completions"),
    "twilio-sms": (_twilio_sends, "POST /2010-04-01/Accounts/AC1/Messages.json"),
}


@pytest.mark.parametrize("case", list(_REQUESTS))
async def test_an_address_in_a_no_proxy_range_is_reached_directly(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    drive, request_line = _REQUESTS[case]
    async with vendor_and_proxy(_COMPLETION) as (vendor, proxy):
        set_proxy_environment(monkeypatch, all_proxy=proxy.url, no_proxy=_NO_PROXY)
        await drive(vendor.url)

    assert proxy.requests == []
    assert vendor.requests == [request_line]


# Every provider whose HTTP client RoomKit builds on httpx2, as an integrator
# builds it. Each builds its client when it is built.
_PROVIDERS: dict[str, Callable[[], Any]] = {
    "twilio-sms": lambda: TwilioSMSProvider(
        TwilioConfig(account_sid="AC1", auth_token="t", from_number=_NUMBER)
    ),
    "twilio-rcs": lambda: TwilioRCSProvider(
        TwilioRCSConfig(account_sid="AC1", auth_token="t", messaging_service_sid="MG1")
    ),
    "telnyx-sms": lambda: TelnyxSMSProvider(TelnyxConfig(api_key="k", from_number=_NUMBER)),
    "telnyx-rcs": lambda: TelnyxRCSProvider(TelnyxRCSConfig(api_key="k", agent_id="agent")),
    "sinch-sms": lambda: SinchSMSProvider(
        SinchConfig(service_plan_id="sp", api_token="t", from_number=_NUMBER)
    ),
    "voicemeup-sms": lambda: VoiceMeUpSMSProvider(
        VoiceMeUpConfig(username="u", auth_token="t", from_number=_NUMBER)
    ),
    "sendgrid": lambda: SendGridProvider(SendGridConfig(api_key="k", from_email="a@example.com")),
    "elasticemail": lambda: ElasticEmailProvider(
        ElasticEmailConfig(api_key="k", from_email="a@example.com")
    ),
    "messenger": lambda: FacebookMessengerProvider(MessengerConfig(page_access_token="t")),
    "telegram": lambda: TelegramBotProvider(TelegramConfig(bot_token="t")),
    "webhook-http": lambda: WebhookHTTPProvider(
        HTTPProviderConfig(webhook_url="https://93.184.215.14/hook")
    ),
}


@pytest.mark.parametrize("case", list(_PROVIDERS))
async def test_a_provider_builds_under_an_ipv6_range_in_no_proxy(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_proxy_environment(monkeypatch, no_proxy="fd00::/8")

    provider = _PROVIDERS[case]()

    await provider.close()
