"""SDK configuration and offline catalogue for Meta chat."""

from __future__ import annotations

import pytest

from roomkit.providers.meta.config import MetaConfig
from roomkit.providers.meta.models import MODELS


class TestConfig:
    def test_defaults(self) -> None:
        cfg = MetaConfig(api_key="k")
        assert cfg.base_url == "https://api.meta.ai/v1"
        assert cfg.model == "muse-spark-1.3"
        assert cfg.use_max_completion_tokens is True
        assert cfg.include_stream_usage is True

    def test_a_key_no_header_can_carry_is_refused_without_echoing_it(self) -> None:
        with pytest.raises(ValueError, match="non-ASCII") as info:
            MetaConfig(api_key="sk-secret…")
        assert "sk-secret" not in str(info.value)

    def test_client_points_at_meta(self) -> None:
        assert MetaConfig(api_key="key").base_url == "https://api.meta.ai/v1"


class TestCatalog:
    @pytest.mark.parametrize(
        ("model", "cached_tokens", "cost"),
        [
            ("muse-ember-1.0", 100_000, 0.0109),
            ("muse-ember-1.0", 100_001, 0.032700012),
            # Ember 1.1 has no long-context rates.
            ("muse-ember-1.1", 100_001, 0.007550002),
        ],
    )
    def test_ember_prices_the_whole_request_above_200k_including_cache(
        self, model: str, cached_tokens: int, cost: float
    ) -> None:
        ember = next(m for m in MODELS if m.id == model)
        assert ember.pricing is not None
        assert ember.pricing.cost_for(
            {
                "input_tokens": 100_000,
                "cache_read_input_tokens": cached_tokens,
                "output_tokens": 1_000,
            }
        ) == pytest.approx(cost)

    def test_every_model_is_priced_and_reasons(self) -> None:
        for model in MODELS:
            assert model.pricing is not None
            assert "thinking" in model.capabilities
            assert model.context_window == 1_048_576

    def test_contributor_ids_say_what_they_cost(self) -> None:
        contributors = [m for m in MODELS if m.id.endswith("-contributor")]
        assert contributors
        assert all("Meta trains on the traffic" in (m.display_name or "") for m in contributors)
        assert all(m.id != MetaConfig(api_key="k").model for m in contributors)
