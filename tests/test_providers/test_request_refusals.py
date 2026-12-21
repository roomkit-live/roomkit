"""What a provider knows of its vendor before the request (RFC §6.7, RMK-309).

A model OpenAI's Chat Completions does not serve, or one that takes no
function tools there, fails before the request; Anthropic flags a tool result
whose call did not succeed.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import httpx2
import pytest

from roomkit.providers.ai.base import (
    AIContext,
    AIMessage,
    AITool,
    AIToolResultPart,
    ProviderError,
)
from roomkit.providers.openai.config import OpenAIConfig
from tests.test_providers.chat_http import anthropic_messages

_TOOLS = [AITool(name="now", description="d")]


def _openai(model: str, **config: Any) -> Any:
    from roomkit.providers.openai.ai import OpenAIAIProvider

    receive = MagicMock(return_value=httpx2.Response(400, json={"error": {"message": "sent"}}))
    return OpenAIAIProvider(
        OpenAIConfig(api_key="k", model=model, **config), transport=httpx2.MockTransport(receive)
    ), receive


def _context(*, tools: bool) -> AIContext:
    return AIContext(
        messages=[AIMessage(role="user", content="hi")], tools=_TOOLS if tools else []
    )


class TestOpenAIModelsChatRefuses:
    @pytest.mark.parametrize(
        "model", ["gpt-6-astra", "gpt-6.1-sol", "gpt-6.2-astra", "gpt-6.2-sol"]
    )
    async def test_tools_for_a_model_that_takes_none_fail_before_the_request(
        self, model: str
    ) -> None:
        provider, receive = _openai(model)

        with pytest.raises(ProviderError, match="takes no function tools") as raised:
            await provider.generate(_context(tools=True))

        assert raised.value.retryable is False
        assert raised.value.before_request is True
        receive.assert_not_called()

    async def test_the_same_model_without_tools_is_asked(self) -> None:
        provider, receive = _openai("gpt-6-astra")

        with pytest.raises(ProviderError) as failure:
            await provider.generate(_context(tools=False))

        assert failure.value.status_code == 400
        receive.assert_called_once()

    @pytest.mark.parametrize("model", ["gpt-5.5-pro", "gpt-5.4-pro"])
    async def test_a_responses_only_model_fails_before_the_request(self, model: str) -> None:
        provider, receive = _openai(model)

        with pytest.raises(ProviderError, match="Responses API only") as raised:
            [e async for e in provider.generate_structured_stream(_context(tools=False))]

        assert raised.value.before_request is True

        receive.assert_not_called()

    async def test_a_server_behind_a_base_url_decides(self) -> None:
        provider, receive = _openai("gpt-6-astra", base_url="http://localhost:8000/v1")

        with pytest.raises(ProviderError) as failure:
            await provider.generate(_context(tools=True))

        assert failure.value.status_code == 400
        receive.assert_called_once()


def _result(*, is_error: bool) -> AIMessage:
    part = AIToolResultPart(tool_call_id="t1", name="now", result="r", is_error=is_error)
    return AIMessage(role="tool", content=[part])


class TestAnthropicErrorFlag:
    def test_a_result_whose_call_did_not_succeed_is_flagged(self) -> None:
        [message] = anthropic_messages([_result(is_error=True)])

        assert message["content"][0]["is_error"] is True

    def test_a_served_result_carries_no_flag(self) -> None:
        [message] = anthropic_messages([_result(is_error=False)])

        assert "is_error" not in message["content"][0]
