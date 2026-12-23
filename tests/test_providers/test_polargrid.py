"""SDK configuration and offline catalogue for PolarGrid chat."""

from __future__ import annotations

from typing import Any

import pytest

from roomkit.providers.polargrid.config import PolarGridConfig


def _config(**overrides: Any) -> PolarGridConfig:
    defaults: dict[str, Any] = {"api_key": "pg_test", "model": "qwen-3.5-27b"}
    defaults.update(overrides)
    return PolarGridConfig(**defaults)


class TestPolarGridModels:
    def test_available_models_catalog(self) -> None:
        from roomkit.providers.polargrid import PolarGridAIProvider

        provider = PolarGridAIProvider(_config())
        models = provider.available_models()
        by_id = {m.id: m for m in models}
        # The public lineup is one model. qwen-3.5-27b was retired on
        # 2026-08-20 (404 model_not_loaded everywhere) and qwen-3.6-35b-a3b
        # is a customer pilot served from no public edge: neither is offered.
        assert set(by_id) == {"qwen-3.8-27b"}
        qwen38 = by_id["qwen-3.8-27b"]
        assert qwen38.display_name == "Qwen 3.8 27B"
        assert qwen38.context_window == 262_144
        # Thinking validated live on yto-01; image input refused server-side
        # ("does not support image input"), so text-only.
        assert "thinking" in qwen38.capabilities
        assert qwen38.supports_vision is False
        # The vendor publishes a list price for it (models page).
        assert qwen38.pricing is not None
        assert qwen38.pricing.input_per_million == 0.20
        assert qwen38.pricing.output_per_million == 0.75

    def test_available_models_is_offline_classmethod(self) -> None:
        # Callable on the class without an SDK/instance (no network/key).
        from roomkit.providers.polargrid.ai import PolarGridAIProvider

        ids = [m.id for m in PolarGridAIProvider.available_models()]
        assert ids == ["qwen-3.8-27b"]

    def test_available_regions_catalog(self) -> None:
        from roomkit.providers.polargrid import PolarGridAIProvider

        provider = PolarGridAIProvider(_config())
        regions = provider.available_regions()
        by_id = {r.id: r for r in regions}
        # Every edge the SDK can route, with the Canada/US residency split.
        # yul-02 left the vendor's published list with the qwen-3.6 pilot but
        # the SDK still routes it and it still answers, so it stays.
        assert len(regions) == 16
        assert by_id["yul-02"].name == "Montreal 02"
        assert by_id["yul-02"].location == "Canada East"
        canadian = [r.id for r in regions if (r.location or "").startswith("Canada")]
        assert set(canadian) == {"yto-01", "yul-01", "yul-02", "yvr-02"}
        # The edges that came online after the first snapshot. roomkit refused
        # them until 2026-08-05 even though the SDK routes them, which made a
        # valid region look like a typo.
        assert {"was-01", "mia-01", "chi-01", "sfo-03", "lax-01", "sea-01", "phx-01"} <= set(by_id)
        assert all((by_id[r].location or "").startswith("US") for r in ("lax-01", "mia-01"))


class TestPolarGridConfig:
    def test_defaults(self) -> None:
        config = PolarGridConfig(api_key="pg_test")
        assert config.model == "qwen-3.8-27b"
        assert config.region is None
        assert config.top_p == 0.9
        assert config.timeout == 30.0
        assert config.max_retries == 0
        assert config.debug is False

    def test_overrides(self) -> None:
        config = PolarGridConfig(
            api_key="pg_test",
            model="qwen-3.5-27b",
            region="vancouver",
            max_tokens=2048,
            debug=True,
        )
        assert config.model == "qwen-3.5-27b"
        assert config.region == "vancouver"
        assert config.max_tokens == 2048
        assert config.debug is True

    @pytest.mark.parametrize("region", ["yul-02", "toronto", "MONTREAL", "sf", None])
    def test_valid_region_accepted(self, region: str | None) -> None:
        # Edge ids, friendly aliases (case-insensitive), and None all pass.
        assert PolarGridConfig(api_key="pg_test", region=region).region == region

    @pytest.mark.parametrize("region", ["yul-2", "quebec", "yto-99", ""])
    def test_unknown_region_rejected(self, region: str) -> None:
        # A typo like "yul-2" must fail loudly at construction, not later with
        # an opaque DNS error from an unroutable host.
        with pytest.raises(ValueError, match=rf"unknown PolarGrid region {region!r}"):
            PolarGridConfig(api_key="pg_test", region=region)
