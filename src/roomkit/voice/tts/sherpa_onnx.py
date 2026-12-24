"""Compatibility imports for sherpa_onnx speech synthesis."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.tts.sherpa_onnx import (
        SherpaOnnxTTSConfig,
        SherpaOnnxTTSProvider,
    )
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.tts",
        "roomkit_providers.tts.sherpa_onnx",
    }:
        raise
    raise ImportError(
        "sherpa_onnx requires roomkit-providers>=0.13.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.13.0'."
    ) from exc

__all__ = ["SherpaOnnxTTSConfig", "SherpaOnnxTTSProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "SherpaOnnxTTSConfig": "roomkit_providers.tts.sherpa_onnx.SherpaOnnxTTSConfig",
        "SherpaOnnxTTSProvider": "roomkit_providers.tts.sherpa_onnx.SherpaOnnxTTSProvider",
    },
)
