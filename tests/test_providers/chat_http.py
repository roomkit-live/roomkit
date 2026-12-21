"""Capture requests from the public chat constructors without a vendor account."""

from __future__ import annotations

import asyncio
import json
from typing import Any, NamedTuple

import httpx
import httpx2
import pytest

from roomkit.providers.ai import AIContext, AIMessage, ProviderError
from roomkit.providers.anthropic import AnthropicAIProvider, AnthropicConfig
from roomkit.providers.gemini import GeminiAIProvider, GeminiConfig
from tests.text_conformance.loopback import chat_server


class Chat(NamedTuple):
    provider: type
    config: Any

    def sent(self, context: AIContext) -> dict[str, Any]:
        return asyncio.run(self.capture(context))

    async def capture(self, context: AIContext) -> dict[str, Any]:
        return json.loads((await self.request(context)).content)

    async def request(self, context: AIContext) -> httpx.Request:
        """Stop at the first HTTP request. A local 400 avoids any retry."""
        vendor = self.provider.__module__.split(".")[2]
        with pytest.MonkeyPatch.context() as patch:
            async with chat_server(patch, vendor) as server:
                server.answer = lambda _: httpx.Response(
                    400, json={"error": {"message": "received"}}
                )
                if vendor in {"gemini", "anthropic", "polargrid"}:
                    config = self.config
                    if vendor == "polargrid":
                        config = config.model_copy(update={"region": "yul-02"})
                    provider = self.provider(config)
                else:

                    def receive(request: httpx2.Request) -> httpx2.Response:
                        server.requests.append(
                            httpx.Request(
                                request.method, str(request.url), content=request.content
                            )
                        )
                        return httpx2.Response(400, json={"error": {"message": "received"}})

                    provider = self.provider(self.config, transport=httpx2.MockTransport(receive))
                server.clients.append(provider)
                with pytest.raises(ProviderError) as caught:
                    await provider.generate(context)
                if caught.value.before_request:
                    assert not server.requests
                    raise caught.value
                assert caught.value.status_code == 400, str(caught.value)
                (request,) = server.requests
                return request


def anthropic_body(config: AnthropicConfig, context: AIContext) -> dict[str, Any]:
    return Chat(AnthropicAIProvider, config).sent(context)


def anthropic_messages(messages: list[AIMessage]) -> list[dict[str, Any]]:
    config = AnthropicConfig(
        api_key="test", model="claude-sonnet-5-5", enable_prompt_caching=False
    )
    return anthropic_body(config, AIContext(messages=messages))["messages"]


def gemini_contents(messages: list[AIMessage]) -> list[dict[str, Any]]:
    config = GeminiConfig(api_key="test", model="gemini-3.8-flash")
    return Chat(GeminiAIProvider, config).sent(AIContext(messages=messages))["contents"]
