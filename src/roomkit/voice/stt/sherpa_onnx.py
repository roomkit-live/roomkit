"""Compatibility imports for native Sherpa-ONNX speech recognition."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.stt.sherpa_onnx import SherpaOnnxSTTConfig, SherpaOnnxSTTProvider
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.stt",
        "roomkit_providers.stt.sherpa_onnx",
    }:
        raise
    raise ImportError(
        "Sherpa-ONNX speech recognition requires roomkit-providers>=0.11.0. "
        "Run python -m pip install --upgrade 'roomkit-providers[sherpa-onnx]>=0.11.0'."
    ) from exc

__all__ = ["SherpaOnnxSTTConfig", "SherpaOnnxSTTProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "SherpaOnnxSTTConfig": "roomkit_providers.stt.sherpa_onnx.SherpaOnnxSTTConfig",
        "SherpaOnnxSTTProvider": "roomkit_providers.stt.sherpa_onnx.SherpaOnnxSTTProvider",
    },
)
