"""SDK configuration and offline catalogue for DeepSeek chat."""

from __future__ import annotations

from typing import Any

import pytest

from roomkit.providers.ai.base import (
    AIMessage,
    AITextPart,
    AIThinkingPart,
    AIToolCallPart,
    ModelInfo,
)
from roomkit.providers.ai.chat_request import ChatDialect, chat_messages
from roomkit.providers.deepseek.ai import DEEPSEEK_CHAT
from roomkit.providers.deepseek.config import DeepSeekConfig


def _config(**overrides: Any) -> DeepSeekConfig:
    defaults: dict[str, Any] = {"api_key": "sk-test-key", "model": "deepseek-v4-pro"}
    defaults.update(overrides)
    return DeepSeekConfig(**defaults)


class TestDeepSeekConfig:
    def test_defaults(self) -> None:
        cfg = _config()
        assert cfg.base_url == "https://api.deepseek.com/v1"
        # DeepSeek never adopted max_completion_tokens, so the parent's
        # conservative default is the correct one here.
        assert cfg.use_max_completion_tokens is False
        assert cfg.enable_thinking is None
        assert cfg.reasoning_effort is None

    def test_model_is_required(self) -> None:
        with pytest.raises(ValueError, match="model"):
            DeepSeekConfig(api_key="sk-test-key")  # type: ignore[call-arg]

    def test_inherits_openai_request_fields(self) -> None:
        # Subclassing OpenAIConfig means every request field the inherited
        # provider reads exists here — guards against config drift.
        cfg = _config(extra_body={"top_k": 20})
        assert cfg.extra_body == {"top_k": 20}
        assert cfg.supports_custom_temperature is True
        assert cfg.timeout == 30.0

    def test_custom_base_url(self) -> None:
        assert (
            _config(base_url="https://proxy.internal/v1").base_url == "https://proxy.internal/v1"
        )


class TestDeepSeekCatalog:
    def test_available_models_nonempty_and_unique(self) -> None:
        from roomkit.providers.deepseek.ai import DeepSeekAIProvider

        models = DeepSeekAIProvider.available_models()
        assert models
        assert all(isinstance(m, ModelInfo) for m in models)
        ids = [m.id for m in models]
        assert len(ids) == len(set(ids))
        assert all(m.id.startswith("deepseek-") for m in models)

    def test_every_model_priced_and_sized(self) -> None:
        from roomkit.providers.deepseek.ai import DeepSeekAIProvider

        for model in DeepSeekAIProvider.available_models():
            assert model.context_window, f"{model.id} has no context window"
            assert model.pricing is not None, f"{model.id} has no price"
            assert model.pricing.cache_read_per_million is not None

    def test_no_model_claims_vision(self) -> None:
        # DeepSeek's API is text-only; a True here would let images through to
        # an endpoint that rejects them.
        from roomkit.providers.deepseek.ai import DeepSeekAIProvider

        assert all(m.supports_vision is False for m in DeepSeekAIProvider.available_models())

    def test_configured_model_reports_no_vision(self) -> None:
        from roomkit.providers.deepseek import DeepSeekAIProvider

        assert DeepSeekAIProvider(_config()).supports_vision is False
        assert DeepSeekAIProvider(_config(model="deepseek-v5-unknown")).supports_vision is False


class TestReasoningReplay:
    """Earlier reasoning goes back in ``reasoning_content``: in thinking mode
    DeepSeek refuses a tool round of the turn in progress without it, absent
    or null, with a 400, unless it issued the round's call ids itself a moment
    ago (measured 2026-10-02)."""

    _CALL = AIToolCallPart(id="c1", name="lookup", arguments={"q": "a"})

    def _assistant(self, *parts: AITextPart | AIThinkingPart | AIToolCallPart) -> dict[str, Any]:
        history = [
            AIMessage(role="user", content="go"),
            AIMessage(role="assistant", content=list(parts)),
        ]
        return chat_messages(history, None, DEEPSEEK_CHAT, provider="deepseek")[1]

    def test_a_tool_round_carries_its_reasoning_in_the_field(self) -> None:
        sent = self._assistant(
            AIThinkingPart(thinking="why"), AITextPart(text="Looking."), self._CALL
        )

        assert (sent["reasoning_content"], sent["content"]) == ("why", "Looking.")

    def test_a_tool_round_that_did_not_reason_carries_the_field_empty(self) -> None:
        assert self._assistant(self._CALL)["reasoning_content"] == ""

    def test_an_answer_that_did_not_reason_carries_no_field(self) -> None:
        assert "reasoning_content" not in self._assistant(AITextPart(text="Done."))

    def test_an_answer_that_reasoned_carries_its_reasoning_in_the_field(self) -> None:
        sent = self._assistant(AIThinkingPart(thinking="why"), AITextPart(text="Done."))

        assert sent["reasoning_content"] == "why"
        assert sent["content"] == [{"type": "text", "text": "Done."}]

    def test_a_required_field_needs_a_field(self) -> None:
        with pytest.raises(ValueError, match="thinking_field"):
            ChatDialect(round_thinking_required=True)
