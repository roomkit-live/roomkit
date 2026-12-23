"""SDK configuration and offline catalogue for OpenRouter chat."""

from __future__ import annotations

from typing import Any

import httpx2
import pytest
from pydantic import ValidationError

from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.openrouter.config import OpenRouterConfig


def _config(**overrides: Any) -> OpenRouterConfig:
    defaults: dict[str, Any] = {
        "api_key": "or-test-key",
        "model": "anthropic/claude-sonnet-4.5",
    }
    defaults.update(overrides)
    return OpenRouterConfig(**defaults)


class TestOpenRouterConfig:
    def test_defaults_inherited_from_openai(self) -> None:
        cfg = _config()
        assert cfg.base_url == "https://openrouter.ai/api/v1"
        assert cfg.max_tokens == 1024
        assert cfg.timeout == 30.0
        assert cfg.site_url is None
        assert cfg.app_name is None

    def test_model_is_required(self) -> None:
        # The whole point of OpenRouter is choosing a model — no default.
        with pytest.raises(ValidationError):
            OpenRouterConfig(api_key="key")  # type: ignore[call-arg]

    def test_custom_base_url_and_attribution(self) -> None:
        cfg = _config(
            base_url="https://proxy.internal/api/v1",
            site_url="https://myapp.example",
            app_name="My App",
        )
        assert cfg.base_url == "https://proxy.internal/api/v1"
        assert cfg.site_url == "https://myapp.example"
        assert cfg.app_name == "My App"

    def test_inherits_openai_request_fields(self) -> None:
        # Subclassing OpenAIConfig means every request field the provider reads
        # exists here — guards against the Azure-style config-drift bug.
        cfg = _config(reasoning_effort="high", use_max_completion_tokens=True)
        assert cfg.reasoning_effort == "high"
        assert cfg.use_max_completion_tokens is True
        assert cfg.supports_custom_temperature is True


class TestOpenRouterCatalog:
    def test_available_models_nonempty_and_unique(self) -> None:
        from roomkit.providers.openrouter.ai import OpenRouterAIProvider

        models = OpenRouterAIProvider.available_models()
        assert models
        assert all(isinstance(m, ModelInfo) for m in models)
        ids = [m.id for m in models]
        assert len(ids) == len(set(ids))
        # OpenRouter slugs are namespaced as "<provider>/<model>".
        assert all("/" in m.id for m in models)

    async def test_parse_model_maps_metadata(self) -> None:
        info = await _model(
            {
                "id": "anthropic/claude-sonnet-4.5",
                "name": "Anthropic: Claude Sonnet 4.5",
                "context_length": 1_000_000,
                "architecture": {"input_modalities": ["text", "image"]},
            }
        )
        assert info.id == "anthropic/claude-sonnet-4.5"
        assert info.display_name == "Anthropic: Claude Sonnet 4.5"
        assert info.context_window == 1_000_000
        assert info.supports_vision is True

    async def test_parse_model_vision_false_for_text_only(self) -> None:
        info = await _model(
            {"id": "deepseek/deepseek-v4-pro", "architecture": {"input_modalities": ["text"]}}
        )
        assert info.supports_vision is False

    async def test_parse_model_vision_unknown_when_no_modalities(self) -> None:
        info = await _model({"id": "some/model"})
        assert info.supports_vision is None
        assert info.context_window is None

    @pytest.mark.asyncio
    async def test_list_models_maps_and_merges(self) -> None:
        # Read over the wire, through the provider's SDK client and its key.
        from roomkit.providers.openrouter.ai import OpenRouterAIProvider

        payload = {
            "data": [
                {
                    "id": "openai/gpt-5.5",
                    "name": "OpenAI: GPT-5.5",
                    "context_length": 1_050_000,
                    "architecture": {"input_modalities": ["text", "image"]},
                },
                {"id": "some/unknown-model"},
            ]
        }
        seen: list[httpx2.Request] = []

        def openrouter(request: httpx2.Request) -> httpx2.Response:
            seen.append(request)
            return httpx2.Response(200, json=payload)

        provider = OpenRouterAIProvider(_config(), transport=httpx2.MockTransport(openrouter))
        try:
            models = {m.id: m for m in await provider.list_models()}
        finally:
            await provider.close()

        [request] = seen
        assert str(request.url) == "https://openrouter.ai/api/v1/models"
        assert request.headers["authorization"] == "Bearer or-test-key"
        assert models["openai/gpt-5.5"].display_name == "OpenAI: GPT-5.5"
        assert models["openai/gpt-5.5"].supports_vision is True
        # Unknown live id passes through with id only.
        assert models["some/unknown-model"].display_name is None

    @pytest.mark.asyncio
    async def test_list_models_backfills_from_curated(self) -> None:
        item = await _model({"id": "anthropic/claude-opus-4.8"})
        assert item.context_window == 1_000_000
        assert item.display_name == "Claude Opus 4.8"


async def _model(item: dict[str, Any]) -> ModelInfo:
    from roomkit.providers.openrouter import OpenRouterAIProvider

    transport = httpx2.MockTransport(lambda _: httpx2.Response(200, json={"data": [item]}))
    provider = OpenRouterAIProvider(_config(), transport=transport)
    try:
        [result] = await provider.list_models()
        return result
    finally:
        await provider.close()
