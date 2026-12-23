"""SDK configuration and offline catalogue for xAI chat."""

from __future__ import annotations

from typing import Any

from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.xai.config import XAIConfig


def _config(**overrides: Any) -> XAIConfig:
    defaults: dict[str, Any] = {"api_key": "xai-test-key"}
    defaults.update(overrides)
    return XAIConfig(**defaults)


class TestXAIConfig:
    def test_defaults(self) -> None:
        cfg = _config()
        assert cfg.base_url == "https://api.x.ai/v1"
        assert cfg.model == "grok-4.7"
        # xAI deprecated max_tokens, and supports stream usage — both flipped
        # relative to the OpenAI parent's defaults.
        assert cfg.use_max_completion_tokens is True
        assert cfg.include_stream_usage is True

    def test_inherits_openai_request_fields(self) -> None:
        # Subclassing OpenAIConfig means every request field the inherited
        # provider reads exists here — guards against config drift.
        cfg = _config(reasoning_effort="low", extra_body={"top_k": 20})
        assert cfg.reasoning_effort == "low"
        assert cfg.extra_body == {"top_k": 20}
        assert cfg.supports_custom_temperature is True
        assert cfg.timeout == 30.0

    def test_custom_base_url(self) -> None:
        assert _config(base_url="https://proxy.internal/v1").base_url == (
            "https://proxy.internal/v1"
        )


class TestXAICatalog:
    def test_available_models_nonempty_and_unique(self) -> None:
        from roomkit.providers.xai.ai import XAIAIProvider

        models = XAIAIProvider.available_models()
        assert models
        assert all(isinstance(m, ModelInfo) for m in models)
        ids = [m.id for m in models]
        assert len(ids) == len(set(ids))
        assert all(m.id.startswith("grok-") for m in models)

    def test_every_model_declares_context_window_and_vision(self) -> None:
        from roomkit.providers.xai.ai import XAIAIProvider

        for model in XAIAIProvider.available_models():
            assert model.context_window, f"{model.id} has no context window"
            assert model.supports_vision is True, f"{model.id} should be multimodal"

    def test_flagship_is_first(self) -> None:
        # The catalog order drives pickers; grok-4.7 is the current flagship and
        # the XAIConfig default.
        from roomkit.providers.xai.ai import XAIAIProvider

        assert XAIAIProvider.available_models()[0].id == "grok-4.7"
        assert _config().model == XAIAIProvider.available_models()[0].id
