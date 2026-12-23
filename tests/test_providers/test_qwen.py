"""SDK configuration and offline catalogue for Qwen chat."""

from __future__ import annotations

from typing import Any

import pytest

from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.qwen.config import QwenConfig


def _config(**overrides: Any) -> QwenConfig:
    defaults: dict[str, Any] = {"api_key": "sk-test-key", "model": "qwen3.7-max"}
    defaults.update(overrides)
    return QwenConfig(**defaults)


class TestQwenConfig:
    def test_defaults(self) -> None:
        cfg = _config()
        assert cfg.base_url == "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
        assert cfg.enable_thinking is None
        assert cfg.reasoning_effort is None

    def test_model_is_required(self) -> None:
        with pytest.raises(ValueError, match="model"):
            QwenConfig(api_key="sk-test-key")  # type: ignore[call-arg]

    def test_inherits_openai_request_fields(self) -> None:
        # Subclassing OpenAIConfig means every request field the inherited
        # provider reads exists here — guards against config drift.
        cfg = _config(extra_body={"top_k": 20})
        assert cfg.extra_body == {"top_k": 20}
        assert cfg.supports_custom_temperature is True
        assert cfg.timeout == 30.0

    def test_regional_base_url(self) -> None:
        # Beijing, US and the workspace-scoped MaaS forms are all plain
        # overrides — there is no correct default for a workspace id.
        cfg = _config(base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")
        assert cfg.base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"


class TestQwenCatalog:
    def test_available_models_nonempty_and_unique(self) -> None:
        from roomkit.providers.qwen.ai import QwenAIProvider

        models = QwenAIProvider.available_models()
        assert models
        assert all(isinstance(m, ModelInfo) for m in models)
        ids = [m.id for m in models]
        assert len(ids) == len(set(ids))
        assert all(m.id.startswith("qwen") for m in models)

    def test_every_model_declares_a_context_window(self) -> None:
        from roomkit.providers.qwen.ai import QwenAIProvider

        for model in QwenAIProvider.available_models():
            assert model.context_window, f"{model.id} has no context window"

    def test_unpriced_models_are_the_multi_tier_ones(self) -> None:
        # Alibaba tiers VL Plus across three input-length bands, which
        # ModelPricing (one threshold) cannot represent; no rate beats a rate
        # that understates a long-context bill.
        from roomkit.providers.qwen.ai import QwenAIProvider

        unpriced = {m.id for m in QwenAIProvider.available_models() if m.pricing is None}
        assert unpriced == {"qwen3-vl-plus"}

    def test_priced_models_carry_the_cache_read_rate(self) -> None:
        from roomkit.providers.qwen.ai import QwenAIProvider

        priced = [m for m in QwenAIProvider.available_models() if m.pricing is not None]
        assert priced
        for model in priced:
            assert model.pricing is not None
            assert model.pricing.cache_read_per_million is not None
            # Alibaba never charges this provider for a cache write: the 125%
            # rate applies to explicit cache creation, which it never requests.
            assert model.pricing.cache_write_per_million is None
