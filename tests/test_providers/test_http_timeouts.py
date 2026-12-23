"""Every HTTP provider hands its client a timeout that splits connect from read.

A bare float applies the read budget to the TCP connect as well, so a host
that no longer accepts connections is only given up on once the kernel
exhausts its SYN retries (about two minutes), whatever the config says
(RMK-148). Each case builds a provider with distinctive values and reads back
the ``timeout`` its client or SDK constructor actually received, so the test
fails the day an adapter passes the float again.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from types import ModuleType
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import httpx2
import pytest

from roomkit.providers.anthropic.config import AnthropicConfig
from roomkit.providers.azure.ai import AzureAIProvider
from roomkit.providers.azure.config import AzureAIConfig, AzureImageConfig
from roomkit.providers.azure.image import AzureImageProvider
from roomkit.providers.deepseek.ai import DeepSeekAIProvider
from roomkit.providers.deepseek.config import DeepSeekConfig
from roomkit.providers.elasticemail import ElasticEmailConfig
from roomkit.providers.http.config import HTTPProviderConfig
from roomkit.providers.http.provider import WebhookHTTPProvider
from roomkit.providers.litellm.ai import LiteLLMAIProvider
from roomkit.providers.litellm.config import LiteLLMConfig
from roomkit.providers.messenger.config import MessengerConfig
from roomkit.providers.ollama.config import OllamaConfig
from roomkit.providers.openai.ai import OpenAIAIProvider
from roomkit.providers.openai.config import OpenAIConfig, OpenAIImageConfig
from roomkit.providers.openai.image import OpenAIImageProvider
from roomkit.providers.openrouter.ai import OpenRouterAIProvider
from roomkit.providers.openrouter.config import OpenRouterConfig, OpenRouterImageConfig
from roomkit.providers.openrouter.image import OpenRouterImageProvider
from roomkit.providers.polargrid.config import PolarGridConfig
from roomkit.providers.qwen.ai import QwenAIProvider
from roomkit.providers.qwen.config import QwenConfig
from roomkit.providers.sendgrid import SendGridConfig
from roomkit.providers.sinch.config import SinchConfig
from roomkit.providers.telegram.config import TelegramConfig
from roomkit.providers.telnyx.config import TelnyxConfig
from roomkit.providers.telnyx.rcs import TelnyxRCSConfig
from roomkit.providers.twilio.config import TwilioConfig
from roomkit.providers.twilio.rcs import TwilioRCSConfig
from roomkit.providers.utils import http_timeout, httpx_timeout
from roomkit.providers.vllm import VLLMConfig, create_vllm_provider
from roomkit.providers.voicemeup.config import VoiceMeUpConfig
from roomkit.providers.xai.ai import XAIAIProvider
from roomkit.providers.xai.config import XAIConfig, XAIImageConfig
from roomkit.providers.xai.image import XAIImageProvider
from tests.conftest import make_event

# Distinctive on purpose: equal values would let a swapped connect/read pass.
TIMEOUT = 42.0
CONNECT = 3.0
_TIMEOUTS: dict[str, float] = {"timeout": TIMEOUT, "connect_timeout": CONNECT}
_NUMBER = "+15550001111"

Builder = Callable[[], Awaitable[Any]]


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


def _sdk_module() -> MagicMock:
    """A module stub whose constructors record what the provider passed."""
    mod = MagicMock()
    mod.PolarGrid.create = AsyncMock(return_value=MagicMock())
    return mod


# ---------------------------------------------------------------------------
# Builders: one per client construction site in ``providers/``
# ---------------------------------------------------------------------------


async def _webhook_http() -> Any:
    cfg = HTTPProviderConfig(webhook_url="https://93.184.216.34/hook", **_TIMEOUTS)
    seen = []

    def receive(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.extensions["timeout"])
        return httpx2.Response(200, json={})

    provider = WebhookHTTPProvider(cfg, transport=httpx2.MockTransport(receive))
    try:
        result = await provider.send(make_event(body="hi"), "recipient")
        assert result.success
    finally:
        await provider.close()
    [split] = seen
    return httpx2.Timeout(**split)


async def _openrouter_image() -> Any:
    cfg = OpenRouterImageConfig(api_key="k", model="m", **_TIMEOUTS)
    return await _native_timeout(OpenRouterImageProvider, cfg)


async def _native_timeout(constructor: Any, config: Any) -> httpx2.Timeout:
    from roomkit.providers.ai import AIContext, AIMessage, ProviderError
    from roomkit.providers.image import ImageProvider

    seen = []

    def receive(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.extensions["timeout"])
        return httpx2.Response(400, json={"error": {"message": "received"}})

    provider = constructor(config, transport=httpx2.MockTransport(receive))
    try:
        with pytest.raises(ProviderError):
            if isinstance(provider, ImageProvider):
                await provider.generate("fox")
            else:
                await provider.generate(AIContext(messages=[AIMessage(role="user", content="hi")]))
    finally:
        await provider.close()
    [split] = seen
    return httpx2.Timeout(**split)


async def _openai() -> Any:
    return await _native_timeout(
        OpenAIAIProvider, OpenAIConfig(api_key="k", model="m", **_TIMEOUTS)
    )


async def _azure() -> Any:
    cfg = AzureAIConfig(
        api_key="k", azure_endpoint="https://p.services.ai.azure.com", model="m", **_TIMEOUTS
    )
    return await _native_timeout(AzureAIProvider, cfg)


async def _openrouter() -> Any:
    return await _native_timeout(
        OpenRouterAIProvider, OpenRouterConfig(api_key="k", model="m", **_TIMEOUTS)
    )


async def _litellm() -> Any:
    return await _native_timeout(
        LiteLLMAIProvider, LiteLLMConfig(api_key="k", model="m", **_TIMEOUTS)
    )


async def _xai() -> Any:
    return await _native_timeout(XAIAIProvider, XAIConfig(api_key="k", model="m", **_TIMEOUTS))


async def _deepseek() -> Any:
    return await _native_timeout(
        DeepSeekAIProvider, DeepSeekConfig(api_key="k", model="m", **_TIMEOUTS)
    )


async def _qwen() -> Any:
    return await _native_timeout(QwenAIProvider, QwenConfig(api_key="k", model="m", **_TIMEOUTS))


async def _vllm() -> Any:
    return await _native_timeout(create_vllm_provider, VLLMConfig(model="m", **_TIMEOUTS))


async def _openai_image() -> Any:
    return await _native_timeout(
        OpenAIImageProvider, OpenAIImageConfig(api_key="k", model="m", **_TIMEOUTS)
    )


async def _azure_image() -> Any:
    cfg = AzureImageConfig(
        api_key="k", azure_endpoint="https://paint.openai.azure.com", model="m", **_TIMEOUTS
    )
    return await _native_timeout(AzureImageProvider, cfg)


async def _xai_image() -> Any:
    return await _native_timeout(XAIImageProvider, XAIImageConfig(api_key="k", **_TIMEOUTS))


CASES: dict[str, Builder] = {
    "webhook-http": _webhook_http,
    "openrouter-image": _openrouter_image,
    "openai": _openai,
    "azure": _azure,
    "openrouter": _openrouter,
    "litellm": _litellm,
    "xai": _xai,
    "deepseek": _deepseek,
    "qwen": _qwen,
    "vllm": _vllm,
    "openai-image": _openai_image,
    "azure-image": _azure_image,
    "xai-image": _xai_image,
}


@pytest.mark.parametrize("case", list(CASES))
async def test_client_timeout_splits_connect_from_read(case: str) -> None:
    timeout = await CASES[case]()

    kind = httpx2.Timeout
    assert isinstance(timeout, kind), f"a {type(timeout).__module__} {type(timeout).__name__}"
    assert timeout.connect == CONNECT
    assert timeout.read == TIMEOUT
    assert timeout.write == TIMEOUT
    assert timeout.pool == TIMEOUT


@pytest.mark.parametrize(
    ("build", "package"), [(http_timeout, httpx2), (httpx_timeout, httpx)], ids=["httpx2", "httpx"]
)
def test_a_timeout_keeps_timeout_as_the_read_budget(
    build: Callable[[OpenAIConfig], Any], package: ModuleType
) -> None:
    """``http_timeout`` builds httpx2's ``Timeout``, for the clients on
    httpx2; ``httpx_timeout`` httpx's, for those still on httpx."""
    timeout = build(OpenAIConfig(api_key="k", model="m", **_TIMEOUTS))

    assert type(timeout) is package.Timeout
    assert timeout == package.Timeout(TIMEOUT, connect=CONNECT)


# ---------------------------------------------------------------------------
# The default: the SDKs' own 5 s, on every config
# ---------------------------------------------------------------------------

CONFIGS: list[tuple[type[Any], dict[str, Any]]] = [
    (OpenAIConfig, {"api_key": "k", "model": "m"}),
    (OpenAIImageConfig, {"api_key": "k", "model": "m"}),
    (
        AzureAIConfig,
        {"api_key": "k", "azure_endpoint": "https://p.services.ai.azure.com", "model": "m"},
    ),
    (
        AzureImageConfig,
        {"api_key": "k", "azure_endpoint": "https://paint.openai.azure.com", "model": "m"},
    ),
    (XAIImageConfig, {"api_key": "k"}),
    (OllamaConfig, {"model": "m"}),
    (VLLMConfig, {"model": "m"}),
    (PolarGridConfig, {"api_key": "pg_k"}),
    (AnthropicConfig, {"api_key": "k", "model": "claude-opus-5"}),
    (TelnyxConfig, {"api_key": "k", "from_number": _NUMBER}),
    (TelnyxRCSConfig, {"api_key": "k", "agent_id": "agent"}),
    (TwilioConfig, {"account_sid": "AC1", "auth_token": "t", "from_number": _NUMBER}),
    (TwilioRCSConfig, {"account_sid": "AC1", "auth_token": "t", "messaging_service_sid": "MG1"}),
    (SinchConfig, {"service_plan_id": "sp", "api_token": "t", "from_number": _NUMBER}),
    (VoiceMeUpConfig, {"username": "u", "auth_token": "t", "from_number": _NUMBER}),
    (TelegramConfig, {"bot_token": "t"}),
    (MessengerConfig, {"page_access_token": "t"}),
    (HTTPProviderConfig, {"webhook_url": "https://93.184.216.34/hook"}),
    (SendGridConfig, {"api_key": "k", "from_email": "a@example.com"}),
    (ElasticEmailConfig, {"api_key": "k", "from_email": "a@example.com"}),
]


@pytest.mark.parametrize(("config_cls", "kwargs"), CONFIGS, ids=[c.__name__ for c, _ in CONFIGS])
def test_connect_timeout_defaults_to_five_seconds(
    config_cls: type[Any], kwargs: dict[str, Any]
) -> None:
    config = config_cls(**kwargs)

    assert config.connect_timeout == 5.0
    assert config.timeout > config.connect_timeout
