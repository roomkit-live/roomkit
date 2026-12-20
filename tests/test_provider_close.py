"""Check that each long-lived vendor SDK releases its HTTP client (RMK-651).

The tests use the SDK's actual HTTP client offline. Mistral and Ollama
exercise the native close path in their own provider suites. PolarGrid
opens a client per request and holds none between requests.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from roomkit.providers.ai.base import AIProvider
from roomkit.providers.anthropic.ai import AnthropicAIProvider
from roomkit.providers.anthropic.config import AnthropicConfig
from roomkit.providers.gemini.ai import GeminiAIProvider
from roomkit.providers.gemini.config import GeminiConfig
from roomkit.providers.openai.ai import OpenAIAIProvider
from roomkit.providers.openai.config import OpenAIConfig

Built = tuple[AIProvider, Callable[[], bool]]
"""A provider, and whether the HTTP client its SDK opened is closed."""


def _anthropic() -> Built:
    provider = AnthropicAIProvider(AnthropicConfig(api_key="k", model="claude-sonnet-5-5"))
    return provider, provider._client.is_closed


def _openai() -> Built:
    provider = OpenAIAIProvider(OpenAIConfig(api_key="k", model="gpt-4.1"))
    return provider, provider._client.is_closed


def _gemini() -> Built:
    provider = GeminiAIProvider(GeminiConfig(api_key="k"))
    http = provider._http
    assert http is not None
    return provider, lambda: http.is_closed


@pytest.mark.parametrize(
    "build",
    [_anthropic, _openai, _gemini],
    ids=["anthropic", "openai", "gemini"],
)
async def test_close_releases_the_sdk_http_client(build: Callable[[], Built]) -> None:
    provider, is_closed = build()
    assert not is_closed()

    await provider.close()

    assert is_closed()
