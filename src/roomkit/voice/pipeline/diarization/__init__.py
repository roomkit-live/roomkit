"""Speaker diarization providers."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.voice.pipeline.diarization.base import DiarizationProvider, DiarizationResult
from roomkit.voice.pipeline.diarization.mock import MockDiarizationProvider

if TYPE_CHECKING:
    from roomkit.voice.pipeline.diarization.sherpa_onnx import (
        SherpaOnnxDiarizationConfig,
        SherpaOnnxDiarizationProvider,
    )
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "SherpaOnnxDiarizationConfig": "roomkit.voice.pipeline.diarization.sherpa_onnx",
            "SherpaOnnxDiarizationProvider": "roomkit.voice.pipeline.diarization.sherpa_onnx",
        },
    )

__all__ = [
    "DiarizationProvider",
    "DiarizationResult",
    "MockDiarizationProvider",
    "SherpaOnnxDiarizationConfig",
    "SherpaOnnxDiarizationProvider",
]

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
