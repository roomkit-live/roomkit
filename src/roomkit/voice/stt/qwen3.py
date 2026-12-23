"""Deprecated Qwen3-ASR names for the native Sherpa-ONNX provider."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.voice.stt.sherpa_onnx import (
    SherpaOnnxSTTConfig as Qwen3ASRConfig,
)
from roomkit.voice.stt.sherpa_onnx import (
    SherpaOnnxSTTProvider as Qwen3ASRProvider,
)

__all__ = ["Qwen3ASRConfig", "Qwen3ASRProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "Qwen3ASRConfig": "roomkit_providers.stt.sherpa_onnx.SherpaOnnxSTTConfig",
        "Qwen3ASRProvider": "roomkit_providers.stt.sherpa_onnx.SherpaOnnxSTTProvider",
    },
)
