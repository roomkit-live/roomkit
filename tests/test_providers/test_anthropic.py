"""SDK configuration and offline catalogue for Anthropic chat."""

from __future__ import annotations

from typing import Any

import pytest

from roomkit.providers.anthropic.config import AnthropicConfig
from roomkit.providers.anthropic.models import MODELS as ANTHROPIC_MODELS


def _config(**overrides: Any) -> AnthropicConfig:
    defaults: dict[str, Any] = {"api_key": "sk-test-key", "model": "claude-opus-5"}
    defaults.update(overrides)
    return AnthropicConfig(**defaults)


class TestAnthropicAIProvider:
    def test_config_defaults(self) -> None:
        cfg = _config()
        assert cfg.model == "claude-opus-5"
        assert cfg.max_tokens == 1024
        assert cfg.use_adaptive_thinking is True
        assert cfg.supports_custom_temperature is False

    def test_config_preserves_legacy_custom_and_explicit_settings(self) -> None:
        legacy = _config(model="claude-sonnet-4-5")
        custom = _config(base_url="http://localhost:8080")
        explicit = _config(
            use_adaptive_thinking=False,
            supports_custom_temperature=True,
        )

        assert legacy.use_adaptive_thinking is False
        assert legacy.supports_custom_temperature is True
        assert custom.use_adaptive_thinking is False
        assert custom.supports_custom_temperature is True
        assert explicit.use_adaptive_thinking is False
        assert explicit.supports_custom_temperature is True

    _MODERN = {
        "claude-haiku-5-5",
        "claude-opus-5-6",
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-opus-4-8",
        "claude-opus-4-7",
        "claude-sonnet-5-6",
        "claude-sonnet-5-5",
        "claude-sonnet-5",
        "claude-fable-5-2",
        "claude-fable-5-1",
        "claude-fable-5",
        "claude-mythos-5-1",
        "claude-mythos-5",
    }

    @pytest.mark.parametrize("model", [m.id for m in ANTHROPIC_MODELS])
    def test_every_catalogued_model_gets_the_contract_anthropic_documents(
        self, model: str
    ) -> None:
        cfg = _config(model=model)
        modern = model in self._MODERN
        assert cfg.use_adaptive_thinking is modern
        assert cfg.supports_custom_temperature is not modern

    @pytest.mark.parametrize("model", ["claude-opus-6", "claude-haiku-5", "claude-sonnet-6"])
    def test_a_release_nobody_catalogued_gets_the_modern_contract(self, model: str) -> None:
        # The day a model ships, before any catalog knows it: a request built
        # with the old contract is a 400, so the unknown id is the modern one.
        cfg = _config(model=model)
        assert cfg.use_adaptive_thinking is True
        assert cfg.supports_custom_temperature is False

    @pytest.mark.parametrize("model", ["gpt-5", "my-deployment", "anthropic/claude-opus-5"])
    def test_an_id_outside_the_claude_naming_is_left_alone(self, model: str) -> None:
        cfg = _config(model=model)
        assert cfg.use_adaptive_thinking is False
        assert cfg.supports_custom_temperature is True


class TestPerRequestCredential:
    def test_a_per_request_key_is_redacted_everywhere_contexts_are_rendered(self) -> None:
        """Debugging or serializing a turn must never publish its credential."""
        from roomkit.providers.ai.base import API_KEY_METADATA_KEY, AIContext

        canary = "sk-ant-per-request-canary"
        context = AIContext(messages=[], metadata={API_KEY_METADATA_KEY: canary})

        assert canary not in repr(context)
        assert canary not in str(context.model_dump())
        assert canary not in context.model_dump_json()

        # Hooks normally attach the key after construction; that mutation path
        # must receive exactly the same protection.
        context.metadata[API_KEY_METADATA_KEY] = canary
        assert canary not in repr(context.metadata)
        assert canary not in context.model_dump_json()

        context.metadata = {API_KEY_METADATA_KEY: canary}
        assert canary not in repr(context)
        assert canary not in context.model_dump_json()

        copied = context.model_copy(update={"metadata": {API_KEY_METADATA_KEY: canary}})
        assert canary not in repr(copied)
        assert canary not in copied.model_dump_json()


class TestBaseUrlNormalization:
    """``base_url`` is a base, and the SDK owns the path it appends.

    Microsoft Foundry documents its Claude surface as the whole
    ``<resource>/anthropic/v1/messages`` URL, so that is what gets pasted into
    an endpoint field. The SDK appends ``/v1/messages`` to whatever it is
    given, which would post to ``/v1/messages/v1/messages``.
    """

    @pytest.mark.parametrize(
        ("pasted", "expected"),
        [
            (
                "https://res.services.ai.azure.com/anthropic/v1/messages",
                "https://res.services.ai.azure.com/anthropic",
            ),
            (
                "https://res.services.ai.azure.com/anthropic/v1/messages/",
                "https://res.services.ai.azure.com/anthropic",
            ),
            (
                "  https://res.services.ai.azure.com/anthropic/v1/messages  ",
                "https://res.services.ai.azure.com/anthropic",
            ),
        ],
    )
    def test_the_appended_path_is_dropped(self, pasted: str, expected: str) -> None:
        config = AnthropicConfig(api_key="k", model="claude-sonnet-4-5", base_url=pasted)
        assert config.base_url == expected

    @pytest.mark.parametrize(
        "base_url",
        [
            # A Foundry Claude base, already correct.
            "https://res.services.ai.azure.com/anthropic",
            # A bare ``/v1``: not unambiguously wrong, and a gateway may route
            # on it, so it is deliberately left alone.
            "https://gateway.example/anthropic/v1",
            # The Claude Code sandbox proxy, and the vendor endpoint.
            "http://sandbox-service:8001",
            "https://api.anthropic.com",
        ],
    )
    def test_a_legitimate_base_is_left_alone(self, base_url: str) -> None:
        config = AnthropicConfig(api_key="k", model="claude-sonnet-4-5", base_url=base_url)
        assert config.base_url == base_url

    def test_none_stays_none_so_model_profiling_still_applies(self) -> None:
        # ``model_post_init`` profiles first-party models only when no custom
        # base_url is set; the validator must not turn None into a string.
        config = AnthropicConfig(api_key="k", model="claude-opus-4-8")
        assert config.base_url is None
