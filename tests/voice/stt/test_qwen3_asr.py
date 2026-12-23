"""Qwen3-ASR uses the local Sherpa recognizer, including through legacy imports."""

import pytest
from roomkit_providers.stt.sherpa_onnx import SherpaOnnxSTTConfig, SherpaOnnxSTTProvider

from roomkit import voice


def test_old_getters_return_the_native_types() -> None:
    assert voice.get_qwen3_asr_provider() is SherpaOnnxSTTProvider
    assert voice.get_qwen3_asr_config() is SherpaOnnxSTTConfig


def test_legacy_backend_options_cannot_silently_select_another_model() -> None:
    with pytest.raises(ValueError, match="backend"):
        voice.get_qwen3_asr_config()(backend="vllm")
