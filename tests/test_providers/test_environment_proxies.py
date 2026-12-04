"""A provider reads the proxy environment as a host behind a proxy writes it (RMK-2376).

Such a host names its proxy in ``ALL_PROXY`` (or ``HTTPS_PROXY``) and lists in
``NO_PROXY`` what it reaches directly, ranges included (``10.0.0.0/8``,
``fd00::/8``). A request to an address in one of those ranges must go
direct: through the proxy, it fails or leaves the network it was meant to
stay in. httpx2 reads a range from 2.14 on; 2.13 read ``127.0.0.0/8`` as the
one address 127.0.0.0, and sent a request for 127.0.0.2 to the proxy.

Each case drives one request through the provider's public API against the
fake vendor and the fake proxy of :mod:`tests.environment_proxies`.
"""

from __future__ import annotations

import json

import pytest

from roomkit.providers.ai.base import AIContext, AIMessage
from roomkit.providers.openai.ai import OpenAIAIProvider
from roomkit.providers.openai.config import OpenAIConfig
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


async def test_an_address_in_a_no_proxy_range_is_reached_directly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with vendor_and_proxy(_COMPLETION) as (vendor, proxy):
        set_proxy_environment(monkeypatch, all_proxy=proxy.url, no_proxy=_NO_PROXY)
        provider = OpenAIAIProvider(
            OpenAIConfig(api_key="k", model="m", base_url=f"{vendor.url}/v1")
        )
        try:
            await provider.generate(AIContext(messages=[AIMessage(role="user", content="hi")]))
        finally:
            await provider.close()

    assert proxy.requests == []
    assert vendor.requests == ["POST /v1/chat/completions"]
