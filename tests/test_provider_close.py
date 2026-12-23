"""Chat lifetimes are delegated to the same native client as generation."""

from __future__ import annotations

import importlib
from unittest.mock import AsyncMock

import httpx2
import pytest

from roomkit.providers.anthropic.ai import AnthropicAIProvider
from roomkit.providers.anthropic.config import AnthropicConfig
from roomkit.providers.gemini.ai import GeminiAIProvider
from roomkit.providers.gemini.config import GeminiConfig
from roomkit.providers.openai.ai import OpenAIAIProvider
from roomkit.providers.openai.config import OpenAIConfig


@pytest.mark.parametrize(
    ("provider_cls", "config", "vendor", "name"),
    [
        (OpenAIAIProvider, OpenAIConfig(api_key="k", model="gpt-4.1"), "openai", "OpenAI"),
        (
            AnthropicAIProvider,
            AnthropicConfig(api_key="k", model="claude-sonnet-5-5"),
            "anthropic",
            "Anthropic",
        ),
        (GeminiAIProvider, GeminiConfig(api_key="k"), "gemini", "Gemini"),
    ],
)
async def test_close_releases_the_native_client(provider_cls, config, vendor, name, monkeypatch):
    client = getattr(importlib.import_module(f"roomkit_providers.llm.{vendor}"), name)
    close = AsyncMock()
    monkeypatch.setattr(client, "close", close)
    provider = provider_cls(config)
    close.assert_not_called()
    await provider.close()
    close.assert_awaited_once()


async def test_close_releases_the_custom_transport() -> None:
    transport = httpx2.MockTransport(lambda request: httpx2.Response(200))
    transport.aclose = AsyncMock()
    provider = OpenAIAIProvider(OpenAIConfig(api_key="k", model="gpt-4.1"), transport=transport)
    await provider.close()
    await provider.close()
    transport.aclose.assert_awaited_once()
