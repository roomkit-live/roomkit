"""The most tools a provider accepts in one request (RFC §6.4, §6.7).

A provider states its maximum (``AIProvider.max_tools``, ``None`` by default).
Past it a turn runs under Tool Search whatever the channel's ``tool_search``
says, and a request that would still declare more is never made: the turn
fails before it, with an error naming the provider, the maximum and the count.
"""

from __future__ import annotations

import logging

import pytest

from roomkit.channels._tool_search import past_max_tools
from roomkit.channels.ai import AIChannel
from roomkit.models.channel import ChannelBinding
from roomkit.models.context import RoomContext
from roomkit.models.enums import ChannelCategory, ChannelType
from roomkit.models.room import Room
from roomkit.providers.ai.base import AIProvider, ProviderError
from roomkit.providers.ai.mock import MockAIProvider
from roomkit.providers.azure.ai import AzureAIProvider
from roomkit.providers.azure.config import AzureAIConfig
from roomkit.providers.deepseek.ai import DeepSeekAIProvider
from roomkit.providers.deepseek.config import DeepSeekConfig
from roomkit.providers.litellm.ai import LiteLLMAIProvider
from roomkit.providers.litellm.config import LiteLLMConfig
from roomkit.providers.openai.ai import OPENAI_MAX_TOOLS, OpenAIAIProvider
from roomkit.providers.openai.config import OpenAIConfig
from roomkit.providers.openrouter.ai import OpenRouterAIProvider
from roomkit.providers.openrouter.config import OpenRouterConfig
from roomkit.tools.policy import ToolPolicy
from tests.conftest import make_event
from tests.tool_loop_modes import respond

# ---------------------------------------------------------------------------
# The declaration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("api", ["chat_completions", "responses"])
def test_openai_accepts_128_tools_on_both_apis(api: str) -> None:
    provider = OpenAIAIProvider(OpenAIConfig(api_key="k", model="gpt-6-luna", api=api))

    assert provider.max_tools == OPENAI_MAX_TOOLS == 128


@pytest.mark.parametrize("api", ["chat_completions", "responses"])
def test_a_server_behind_base_url_states_no_maximum(api: str) -> None:
    config = OpenAIConfig(
        api_key="k", model="m", api=api, base_url="https://gateway.example.test/v1"
    )

    assert OpenAIAIProvider(config).max_tools is None


@pytest.mark.parametrize(
    "provider",
    [
        pytest.param(
            OpenRouterAIProvider(OpenRouterConfig(api_key="k", model="m")), id="openrouter"
        ),
        pytest.param(
            AzureAIProvider(
                AzureAIConfig(
                    api_key="k", azure_endpoint="https://p.services.ai.azure.com", model="m"
                )
            ),
            id="azure",
        ),
        pytest.param(
            DeepSeekAIProvider(DeepSeekConfig(api_key="k", model="deepseek-chat")),
            id="deepseek",
        ),
        pytest.param(LiteLLMAIProvider(LiteLLMConfig(api_key="k", model="m")), id="litellm"),
    ],
)
def test_a_derivative_of_the_openai_provider_does_not_inherit_its_maximum(
    provider: AIProvider,
) -> None:
    assert provider.max_tools is None


def test_a_provider_states_no_maximum_by_default() -> None:
    assert MockAIProvider(responses=["hi"]).max_tools is None


# ---------------------------------------------------------------------------
# The decision
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("declared", "maximum", "past"),
    [
        (141, 128, True),
        (129, 128, True),
        (128, 128, False),
        (3, 128, False),
        (10_000, None, False),
        (0, None, False),
    ],
)
def test_past_max_tools(declared: int, maximum: int | None, past: bool) -> None:
    assert past_max_tools(declared, maximum) is past


# ---------------------------------------------------------------------------
# A channel's turn
# ---------------------------------------------------------------------------


class LimitedProvider(MockAIProvider):
    """A provider accepting at most ``limit`` tools in one request."""

    def __init__(self, limit: int, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self._limit = limit

    @property
    def max_tools(self) -> int | None:
        return self._limit


def _binding(tools: list[dict]) -> ChannelBinding:
    return ChannelBinding(
        channel_id="ai1",
        room_id="r1",
        channel_type=ChannelType.AI,
        category=ChannelCategory.INTELLIGENCE,
        metadata={"tools": tools},
    )


def _widgets(n: int) -> list[dict]:
    return [{"name": f"widget_{i}", "description": f"Operate widget {i}."} for i in range(n)]


async def _run(ch: AIChannel, tools: list[dict]):
    return await respond(
        ch,
        make_event(body="go", channel_id="sms1"),
        _binding(tools),
        RoomContext(room=Room(id="r1")),
    )


def _names(provider: MockAIProvider, call: int = 0) -> list[str]:
    return [t.name for t in provider.calls[call].tools]


class TestProviderMaxTools:
    async def test_forced_off_past_the_maximum_runs_under_tool_search(
        self, streaming: bool, caplog: pytest.LogCaptureFixture
    ) -> None:
        provider = LimitedProvider(5, responses=["hi"], streaming=streaming)
        ch = AIChannel("ai1", provider=provider, system_prompt="Base.", tool_search=False)

        with caplog.at_level(logging.WARNING, logger="roomkit.channels.ai"):
            await _run(ch, _widgets(5))

        assert _names(provider) == ["find_tools", "list_tools", "read_stored_result"]
        assert "find_tools" in (provider.calls[0].system_prompt or "")
        warning = next(r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
        assert "its 6 tools pass the 5" in warning

    async def test_find_tools_is_served_for_that_turn_alone(self, streaming: bool) -> None:
        """Forced off, the discovery tools are the turn's: a later turn under
        the maximum neither declares nor serves them."""
        provider = LimitedProvider(5, responses=["hi", "again"], streaming=streaming)
        ch = AIChannel("ai1", provider=provider, tool_search=False)

        await _run(ch, _widgets(5))
        await _run(ch, _widgets(2))

        assert "find_tools" in _names(provider, 0)
        assert _names(provider, 1) == ["widget_0", "widget_1", "read_stored_result"]
        assert ch._registry.lookup("find_tools", "r1") is None

    async def test_auto_past_the_maximum_activates_under_its_thresholds(
        self, streaming: bool
    ) -> None:
        provider = LimitedProvider(5, responses=["hi"], streaming=streaming)
        ch = AIChannel(
            "ai1", provider=provider, tool_search_threshold=100, tool_search_threshold_pct=99.0
        )

        await _run(ch, _widgets(5))

        assert _names(provider)[:2] == ["find_tools", "list_tools"]
        assert not any(n.startswith("widget_") for n in _names(provider))

    async def test_at_the_maximum_nothing_changes(
        self, streaming: bool, caplog: pytest.LogCaptureFixture
    ) -> None:
        provider = LimitedProvider(6, responses=["hi"], streaming=streaming)
        ch = AIChannel("ai1", provider=provider, tool_search=False)

        with caplog.at_level(logging.WARNING, logger="roomkit.channels.ai"):
            await _run(ch, _widgets(5))

        assert _names(provider) == [*(f"widget_{i}" for i in range(5)), "read_stored_result"]
        assert not [r for r in caplog.records if r.levelno == logging.WARNING]

    async def test_a_denied_tool_is_not_counted(self, streaming: bool) -> None:
        provider = LimitedProvider(6, responses=["hi"], streaming=streaming)
        ch = AIChannel(
            "ai1", provider=provider, tool_search=False, tool_policy=ToolPolicy(deny=["widget_5"])
        )

        await _run(ch, _widgets(6))

        assert "find_tools" not in _names(provider)
        assert "widget_5" not in _names(provider)

    async def test_no_warning_when_the_settings_turn_it_on_anyway(
        self, streaming: bool, caplog: pytest.LogCaptureFixture
    ) -> None:
        provider = LimitedProvider(5, responses=["hi"], streaming=streaming)
        ch = AIChannel("ai1", provider=provider, tool_search=True)

        with caplog.at_level(logging.WARNING, logger="roomkit.channels.ai"):
            await _run(ch, _widgets(5))

        assert "find_tools" in _names(provider)
        assert not [r for r in caplog.records if r.levelno == logging.WARNING]

    async def test_a_floor_past_the_maximum_fails_before_any_request(
        self, streaming: bool
    ) -> None:
        provider = LimitedProvider(5, responses=["hi"], streaming=streaming)
        ch = AIChannel(
            "ai1",
            provider=provider,
            tool_search=False,
            tool_search_pinned=["widget_0", "widget_1", "widget_2", "widget_3"],
        )

        with pytest.raises(ProviderError) as refused:
            await _run(ch, _widgets(5))

        assert provider.calls == []
        error = refused.value
        assert error.before_request is True
        assert error.retryable is False
        assert error.context_overflow is False
        assert "accepts at most 5 tools in one request" in str(error)
        assert "declares 7" in str(error)

    async def test_a_tool_named_find_tools_fails_the_turn_before_any_request(
        self, streaming: bool
    ) -> None:
        provider = LimitedProvider(5, responses=["hi"], streaming=streaming)
        ch = AIChannel("ai1", provider=provider, tool_search=False)

        with pytest.raises(ProviderError) as refused:
            await _run(ch, [{"name": "find_tools", "description": "Find."}, *_widgets(5)])

        assert provider.calls == []
        assert refused.value.before_request is True
        assert "'find_tools'" in str(refused.value)
