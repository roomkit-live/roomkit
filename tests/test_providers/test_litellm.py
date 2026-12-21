"""SDK configuration and offline catalogue for LiteLLM chat."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from roomkit.providers.litellm.config import LiteLLMConfig


def _config(**overrides: Any) -> LiteLLMConfig:
    defaults: dict[str, Any] = {
        "api_key": "sk-virtual-key",
        "model": "claude-sonnet",
    }
    defaults.update(overrides)
    return LiteLLMConfig(**defaults)


class TestLiteLLMConfig:
    def test_defaults(self) -> None:
        cfg = _config()
        assert cfg.base_url == "http://localhost:4000"
        assert cfg.max_tokens == 1024
        assert cfg.timeout == 30.0
        assert cfg.max_retries == 0

    def test_model_is_required(self) -> None:
        # Which alias routes where is the deployment's decision — no default.
        with pytest.raises(ValidationError):
            LiteLLMConfig(api_key="sk-key")  # type: ignore[call-arg]

    def test_api_key_is_required(self) -> None:
        # A gateway's whole point is per-key auth and budgets.
        with pytest.raises(ValidationError):
            LiteLLMConfig(model="claude-sonnet")  # type: ignore[call-arg]

    def test_inherits_openai_request_fields(self) -> None:
        # Subclassing OpenAIConfig means every request field the provider reads
        # exists here — guards against the Azure-style config-drift bug.
        cfg = _config(reasoning_effort="high", use_max_completion_tokens=True)
        assert cfg.reasoning_effort == "high"
        assert cfg.use_max_completion_tokens is True
        assert cfg.supports_custom_temperature is True
