"""SDK configuration and offline catalogue for Gemini chat."""

from __future__ import annotations

from typing import Any

from roomkit.providers.gemini.config import GeminiConfig


def _config(**overrides: Any) -> GeminiConfig:
    defaults: dict[str, Any] = {"api_key": "test-api-key"}
    defaults.update(overrides)
    return GeminiConfig(**defaults)


class TestGeminiAIProvider:
    def test_config_defaults(self) -> None:
        cfg = _config()
        assert cfg.model == "gemini-3.8-flash"
        assert cfg.max_tokens == 1024
