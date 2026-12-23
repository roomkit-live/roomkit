"""SDK configuration and offline catalogue for vLLM chat."""

from __future__ import annotations

import pytest

from roomkit.providers.vllm.config import VLLMConfig


class TestVLLMConfig:
    def test_required_model(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            VLLMConfig()  # type: ignore[call-arg]

    def test_defaults(self) -> None:
        cfg = VLLMConfig(model="meta-llama/Llama-3-8B")
        assert cfg.model == "meta-llama/Llama-3-8B"
        assert cfg.base_url == "http://localhost:8000/v1"
        assert cfg.api_key.get_secret_value() == "none"
        assert cfg.max_tokens == 1024

    def test_reasoning_knobs_default_none(self) -> None:
        cfg = VLLMConfig(model="m")
        assert cfg.enable_thinking is None
        assert cfg.reasoning_effort is None
        # Unset knobs add nothing: a vanilla body stays vanilla.
        assert cfg.chat_template_kwargs() == {}

    def test_chat_template_kwargs_from_reasoning_knobs(self) -> None:
        cfg = VLLMConfig(model="m", enable_thinking=False, reasoning_effort="low")
        assert cfg.chat_template_kwargs() == {
            "enable_thinking": False,
            "reasoning_effort": "low",
        }

    def test_chat_template_kwargs_keeps_thinking_false(self) -> None:
        # False is a real value, not "unset": it must survive into the kwargs.
        cfg = VLLMConfig(model="m", enable_thinking=False)
        assert cfg.chat_template_kwargs() == {"enable_thinking": False}

    def test_sampling_knobs_default_none(self) -> None:
        cfg = VLLMConfig(model="m")
        assert cfg.top_p is None
        assert cfg.top_k is None
        assert cfg.min_p is None
        assert cfg.presence_penalty is None
        assert cfg.repetition_penalty is None
        # "The server decides" is not the same as sending its documented
        # default, so an unset knob adds nothing to the body.
        assert cfg.sampling_body() == {}

    def test_sampling_body_from_knobs(self) -> None:
        cfg = VLLMConfig(
            model="m",
            top_p=0.8,
            top_k=20,
            min_p=0.0,
            presence_penalty=1.5,
            repetition_penalty=1.0,
        )
        assert cfg.sampling_body() == {
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.0,
        }

    def test_sampling_body_keeps_explicit_zero(self) -> None:
        # Qwen's own guidance sets min_p=0.0 and presence_penalty=0.0 in
        # thinking mode. A truthiness test would drop both as "unset".
        cfg = VLLMConfig(model="m", min_p=0.0, presence_penalty=0.0)
        assert cfg.sampling_body() == {"min_p": 0.0, "presence_penalty": 0.0}

    def test_sampling_body_emits_only_what_was_set(self) -> None:
        cfg = VLLMConfig(model="m", top_k=20)
        assert cfg.sampling_body() == {"top_k": 20}
