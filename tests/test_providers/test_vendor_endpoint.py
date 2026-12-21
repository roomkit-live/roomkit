"""A vendor's official URL written out is the vendor's own endpoint (RMK-484,
RFC §6.7).

Every provider that applies its vendor's rules on the vendor's endpoint only
(the tool-name rule, the catalogue's profile, a modern model's defaults)
reads that endpoint the same way: no ``base_url``, or one of the vendor's
official URLs, whatever its case of scheme and host and its trailing slash.
Any other URL is a server that decides for itself.
"""

from __future__ import annotations

import asyncio

import httpx2
import pytest

from roomkit.providers.ai.base import AIContext, AIMessage, AITool, ProviderError
from roomkit.providers.anthropic.ai import AnthropicAIProvider
from roomkit.providers.anthropic.config import AnthropicConfig
from roomkit.providers.deepseek.ai import DeepSeekAIProvider
from roomkit.providers.deepseek.config import DeepSeekConfig
from roomkit.providers.kimi.ai import KimiAIProvider
from roomkit.providers.kimi.config import KimiConfig
from roomkit.providers.openai.ai import OpenAIAIProvider
from roomkit.providers.openai.config import OpenAIConfig
from roomkit.providers.openai.live import OpenAILiveProvider
from roomkit.providers.openai.live_config import HostedReasoning
from roomkit.providers.openai.realtime import OpenAIRealtimeProvider
from roomkit.providers.vendor_endpoint import is_vendor_endpoint
from tests.test_providers.chat_http import anthropic_body

DOTTED = AITool(name="files.read", description="d")
PROXY = "https://gateway.example.test/v1"


def _checks_names(provider: OpenAIAIProvider) -> bool:
    async def check() -> bool:
        try:
            context = AIContext(messages=[AIMessage(role="user", content="go")], tools=[DOTTED])
            with pytest.raises(ProviderError) as error:
                await provider.generate(context)
            if error.value.before_request:
                assert "files.read" in str(error.value)
                return True
            assert error.value.status_code == 400
            return False
        finally:
            await provider.close()

    return asyncio.run(check())


def _transport() -> httpx2.MockTransport:
    return httpx2.MockTransport(
        lambda _: httpx2.Response(400, json={"error": {"message": "sent"}})
    )


def _openai(base_url: str | None) -> OpenAIAIProvider:
    return OpenAIAIProvider(
        OpenAIConfig(api_key="k", model="gpt-6-luna", base_url=base_url), transport=_transport()
    )


def _anthropic(base_url: str | None) -> AnthropicConfig:
    return AnthropicConfig(api_key="k", model="claude-sonnet-5-5", base_url=base_url)


def _realtime(base_url: str | None) -> OpenAIRealtimeProvider:
    return OpenAIRealtimeProvider(api_key="k", base_url=base_url)


def _live(base_url: str | None) -> OpenAILiveProvider:
    return OpenAILiveProvider(
        api_key="k", base_url=base_url, delegation=HostedReasoning(model="gpt-5.6-terra")
    )


def _deepseek(base_url: str) -> DeepSeekAIProvider:
    config = DeepSeekConfig(api_key="k", model="deepseek-chat", base_url=base_url)
    return DeepSeekAIProvider(config, transport=_transport())


def _kimi(base_url: str) -> KimiAIProvider:
    return KimiAIProvider(
        KimiConfig(api_key="k", model="kimi-k3", base_url=base_url), transport=_transport()
    )


def _anthropic_names_checked(base_url: str | None) -> bool:
    context = AIContext(messages=[AIMessage(role="user", content="go")], tools=[DOTTED])
    try:
        anthropic_body(_anthropic(base_url), context)
    except ProviderError:
        return True
    return False


def _uses_official_profile(url: str | None) -> bool:
    from tests.test_providers.chat_http import Chat

    chat = Chat(OpenAIAIProvider, OpenAIConfig(api_key="k", model="gpt-6-luna", base_url=url))
    body = chat.sent(
        AIContext(
            messages=[AIMessage(role="user", content="go")],
            tools=[AITool(name="lookup", description="d")],
        )
    )
    return body.get("reasoning_effort") == "none"


OWN = {
    "openai-text": (
        lambda url: _checks_names(_openai(url)),
        [None, "https://api.openai.com/v1", "https://API.openai.com/v1/"],
    ),
    "openai-text-profile": (
        lambda url: _uses_official_profile(url),
        [None, "https://api.openai.com/v1"],
    ),
    "openai-max-tools": (
        lambda url: _openai(url).max_tools == 128,
        [None, "https://api.openai.com/v1/"],
    ),
    "anthropic-names": (
        _anthropic_names_checked,
        [None, "https://api.anthropic.com", "https://api.anthropic.com/v1/messages"],
    ),
    "anthropic-defaults": (
        lambda url: _anthropic(url).use_adaptive_thinking,
        [None, "https://api.anthropic.com/"],
    ),
    "anthropic-deferral": (
        lambda url: AnthropicAIProvider(_anthropic(url)).supports_deferred_tools,
        [None, "https://api.anthropic.com"],
    ),
    "openai-realtime": (
        lambda url: _realtime(url)._tool_name_rule is not None,
        [None, "wss://api.openai.com/v1/realtime", "wss://api.openai.com/v1/realtime/"],
    ),
    "gpt-live": (
        lambda url: _live(url)._tool_name_rule is not None,
        [None, "wss://api.openai.com/v1/live/sessions"],
    ),
    "deepseek": (
        lambda url: _checks_names(_deepseek(url)),
        ["https://api.deepseek.com/v1", "https://api.deepseek.com"],
    ),
    "kimi": (
        lambda url: _checks_names(_kimi(url)),
        ["https://api.moonshot.ai/v1", "https://api.moonshot.ai/v1/"],
    ),
}

CASES = [(site, url) for site, (_, urls) in OWN.items() for url in urls]


@pytest.mark.parametrize(("site", "base_url"), CASES)
def test_the_vendor_s_url_written_out_gets_the_vendor_s_rules(
    site: str, base_url: str | None
) -> None:
    applies, _ = OWN[site]

    assert applies(base_url)


@pytest.mark.parametrize("site", list(OWN))
def test_another_server_decides_for_itself(site: str) -> None:
    applies, urls = OWN[site]
    scheme = "wss" if any(url and url.startswith("wss") for url in urls) else "https"

    assert not applies(PROXY.replace("https", scheme))


def test_the_url_is_compared_on_its_scheme_host_and_path() -> None:
    assert is_vendor_endpoint(" HTTPS://Api.OpenAI.com/v1/ ", "https://api.openai.com/v1")
    assert not is_vendor_endpoint("https://api.openai.com/v2", "https://api.openai.com/v1")
    assert not is_vendor_endpoint("http://api.openai.com/v1", "https://api.openai.com/v1")
    assert is_vendor_endpoint("https://api.openai.com:443/v1", "https://api.openai.com/v1")
    assert not is_vendor_endpoint("https://api.openai.com:8443/v1", "https://api.openai.com/v1")
    assert not is_vendor_endpoint("https://u:p@api.openai.com/v1", "https://api.openai.com/v1")
    assert not is_vendor_endpoint("https://api.openai.com:x/v1", "https://api.openai.com/v1")
