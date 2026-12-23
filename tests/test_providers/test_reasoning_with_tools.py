"""A turn with tools carries the reasoning the config says the server takes (RFC §6.7).

Where a provider cannot know the model behind its endpoint (OpenAI behind a
``base_url``, an Azure deployment name, a LiteLLM alias), one rule decides:
``supports_reasoning_effort_with_tools`` on the config. ``True`` sends the
turn's reasoning as on any turn, ``False`` leaves it out, unset leaves it out.
Every case runs on each of the three paths.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from roomkit.providers.ai.base import AIContext, AIMessage, AITool
from roomkit.providers.azure.ai import AzureAIProvider
from roomkit.providers.azure.config import AzureAIConfig
from roomkit.providers.litellm.ai import LiteLLMAIProvider
from roomkit.providers.litellm.config import LiteLLMConfig
from roomkit.providers.openai.ai import OpenAIAIProvider
from roomkit.providers.openai.config import OpenAIConfig
from tests.test_providers.chat_http import Chat

_TOOL = AITool(name="lookup", description="x", parameters={})
_FLAG = "supports_reasoning_effort_with_tools"


def _openai_behind_base_url(**cfg: Any) -> Chat:
    constructor = OpenAIAIProvider
    config = OpenAIConfig(
        api_key="k", model="mercury-2.5", base_url="https://api.compatible.test/v1", **cfg
    )
    return Chat(constructor, config)


def _azure(**cfg: Any) -> AzureAIProvider:
    constructor = AzureAIProvider
    config = AzureAIConfig(
        api_key="k", azure_endpoint="https://res.openai.azure.com", model="o4-mini-prod", **cfg
    )
    return Chat(constructor, config)


def _litellm(**cfg: Any) -> LiteLLMAIProvider:
    constructor = LiteLLMAIProvider
    config = LiteLLMConfig(api_key="k", model="team-reasoner", **cfg)
    return Chat(constructor, config)


PATHS: dict[str, Callable[..., Chat]] = {
    "openai-base-url": _openai_behind_base_url,
    "azure": _azure,
    "litellm": _litellm,
}


@pytest.fixture(params=sorted(PATHS))
def build(request: pytest.FixtureRequest) -> Callable[..., Chat]:
    """The provider of one path whose model this provider cannot know."""
    return PATHS[request.param]


def _context(**overrides: Any) -> AIContext:
    return AIContext(messages=[AIMessage(role="user", content="Hi")], **overrides)


def _sent(provider: Chat, context: AIContext) -> dict[str, Any]:
    return provider.sent(context)


class TestTheConfigDecides:
    def test_a_server_said_to_take_it_gets_the_effort_on_a_tool_turn(
        self, build: Callable[..., Chat]
    ) -> None:
        provider = build(reasoning_effort="low", **{_FLAG: True})

        assert _sent(provider, _context(tools=[_TOOL]))["reasoning_effort"] == "low"

    def test_the_turn_effort_outranks_the_config_there(self, build: Callable[..., Chat]) -> None:
        provider = build(reasoning_effort="high", **{_FLAG: True})

        sent = _sent(provider, _context(tools=[_TOOL], reasoning_effort="minimal"))

        assert sent["reasoning_effort"] == "minimal"

    def test_a_server_said_not_to_take_it_gets_nothing_and_no_warning(
        self, build: Callable[..., Chat]
    ) -> None:
        provider = build(reasoning_effort="low", **{_FLAG: False})

        sent = _sent(provider, _context(tools=[_TOOL], thinking_budget=2048))

        assert "reasoning_effort" not in sent
        assert "thinking" not in sent

    def test_a_turn_without_tools_is_left_as_it_was(self, build: Callable[..., Chat]) -> None:
        provider = build(reasoning_effort="low", **{_FLAG: False})

        assert _sent(provider, _context())["reasoning_effort"] == "low"


class TestUnsaid:
    def test_it_is_left_out_on_repeated_requests(self, build: Callable[..., Chat]) -> None:
        provider = build(reasoning_effort="low")

        first = _sent(provider, _context(tools=[_TOOL]))
        second = _sent(provider, _context(tools=[_TOOL]))

        assert "reasoning_effort" not in first
        assert "reasoning_effort" not in second

    def test_nothing_stated_adds_no_effort(self, build: Callable[..., Chat]) -> None:
        provider = build()

        sent = _sent(provider, _context(tools=[_TOOL]))

        assert "reasoning_effort" not in sent


class TestPathRules:
    """What each path adds to the shared rule."""

    @pytest.mark.parametrize("path", ["openai-base-url", "azure"])
    def test_a_turn_that_states_off_sends_none_where_the_server_takes_it(self, path: str) -> None:
        provider = PATHS[path](reasoning_effort="low", **{_FLAG: True})

        sent = _sent(provider, _context(tools=[_TOOL], reasoning_effort="none"))

        assert sent["reasoning_effort"] == "none"

    def test_litellm_sends_the_budget_where_the_proxy_takes_it(self) -> None:
        provider = _litellm(**{_FLAG: True})

        sent = _sent(provider, _context(tools=[_TOOL], thinking_budget=2048))

        assert sent["thinking"] == {"type": "enabled", "budget_tokens": 2048}

    def test_litellm_leaves_the_budget_out(self) -> None:
        sent = _sent(_litellm(), _context(tools=[_TOOL], thinking_budget=2048))

        assert "thinking" not in sent


class TestOnOpenAIsOwnEndpoint:
    """A model the catalogue tags follows its tag; the config decides the rest."""

    @staticmethod
    def _official(model: str, **cfg: Any) -> Chat:
        constructor = OpenAIAIProvider
        config = OpenAIConfig(api_key="k", model=model, **cfg)
        return Chat(constructor, config)

    @pytest.mark.parametrize("stated", [None, True, False])
    def test_a_tagged_model_follows_the_catalogue_whatever_the_config_states(
        self, stated: bool | None
    ) -> None:
        # gpt-6-luna answers 400 to a tool turn without ``none`` and to one
        # with ``low``: a statement on the config must not take it from there.
        tools = _context(tools=[_TOOL])
        flag = {_FLAG: stated}

        before_5_4 = _sent(self._official("gpt-5.1", reasoning_effort="low", **flag), tools)
        unset = _sent(self._official("gpt-6-luna", **flag), tools)
        from_5_4 = _sent(self._official("gpt-6-luna", reasoning_effort="low", **flag), tools)

        assert before_5_4["reasoning_effort"] == "low"
        assert unset["reasoning_effort"] == "none"
        assert from_5_4["reasoning_effort"] == "none"

    @pytest.mark.parametrize(("stated", "expected"), [(True, "low"), (False, None)])
    def test_the_config_decides_for_a_model_the_catalogue_does_not_tag(
        self, stated: bool, expected: str | None
    ) -> None:
        provider = self._official("gpt-7-preview", reasoning_effort="low", **{_FLAG: stated})

        assert _sent(provider, _context(tools=[_TOOL])).get("reasoning_effort") == expected

    def test_a_model_the_catalogue_does_not_tag_is_left_out_by_default(self) -> None:
        provider = self._official("gpt-7-preview", reasoning_effort="low")

        sent = _sent(provider, _context(tools=[_TOOL]))

        assert "reasoning_effort" not in sent
