"""Compatibility imports for Sherpa-ONNX diarization."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.pipeline.diarization.sherpa_onnx import (
        SherpaOnnxDiarizationConfig,
        SherpaOnnxDiarizationProvider,
    )
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.pipeline",
        "roomkit_providers.pipeline.diarization",
        "roomkit_providers.pipeline.diarization.sherpa_onnx",
    }:
        raise
    raise ImportError(
        "This stage requires roomkit-providers[sherpa-pipeline]>=0.15.0. "
        "Run python -m pip install --upgrade 'roomkit-providers[sherpa-pipeline]>=0.15.0'."
    ) from exc

__all__ = ["SherpaOnnxDiarizationConfig", "SherpaOnnxDiarizationProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "SherpaOnnxDiarizationConfig": (
            "roomkit_providers.pipeline.diarization.SherpaOnnxDiarizationConfig"
        ),
        "SherpaOnnxDiarizationProvider": (
            "roomkit_providers.pipeline.diarization.SherpaOnnxDiarizationProvider"
        ),
    },
)
