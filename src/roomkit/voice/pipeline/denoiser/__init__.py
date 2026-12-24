"""Audio denoiser providers."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.voice.pipeline.denoiser.base import DenoiserProvider
from roomkit.voice.pipeline.denoiser.mock import MockDenoiserProvider
from roomkit.voice.pipeline.denoiser.playback import PlaybackDenoiserProvider

if TYPE_CHECKING:
    from roomkit.voice.pipeline.denoiser.aicoustics import (
        AICousticsDenoiserConfig,
        AICousticsDenoiserProvider,
    )
    from roomkit.voice.pipeline.denoiser.rnnoise import RNNoiseDenoiserProvider
    from roomkit.voice.pipeline.denoiser.sherpa_onnx import (
        SherpaOnnxDenoiserConfig,
        SherpaOnnxDenoiserProvider,
    )
    from roomkit.voice.pipeline.denoiser.webrtc import WebRTCNoiseSuppressorProvider
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "AICousticsDenoiserConfig": "roomkit.voice.pipeline.denoiser.aicoustics",
            "AICousticsDenoiserProvider": "roomkit.voice.pipeline.denoiser.aicoustics",
            "RNNoiseDenoiserProvider": "roomkit.voice.pipeline.denoiser.rnnoise",
            "SherpaOnnxDenoiserConfig": "roomkit.voice.pipeline.denoiser.sherpa_onnx",
            "SherpaOnnxDenoiserProvider": "roomkit.voice.pipeline.denoiser.sherpa_onnx",
            "WebRTCNoiseSuppressorProvider": "roomkit.voice.pipeline.denoiser.webrtc",
        },
    )

__all__ = [
    "AICousticsDenoiserConfig",
    "AICousticsDenoiserProvider",
    "DenoiserProvider",
    "PlaybackDenoiserProvider",
    "MockDenoiserProvider",
    "RNNoiseDenoiserProvider",
    "SherpaOnnxDenoiserConfig",
    "SherpaOnnxDenoiserProvider",
    "WebRTCNoiseSuppressorProvider",
]

_deprecate_provider_exports(
    globals(),
    {
        "AICousticsDenoiserConfig": "roomkit_providers.pipeline.denoiser.AICousticsDenoiserConfig",
        "AICousticsDenoiserProvider": (
            "roomkit_providers.pipeline.denoiser.AICousticsDenoiserProvider"
        ),
        "RNNoiseDenoiserProvider": "roomkit_providers.pipeline.denoiser.RNNoiseDenoiserProvider",
        "SherpaOnnxDenoiserConfig": "roomkit_providers.pipeline.denoiser.SherpaOnnxDenoiserConfig",
        "SherpaOnnxDenoiserProvider": (
            "roomkit_providers.pipeline.denoiser.SherpaOnnxDenoiserProvider"
        ),
        "WebRTCNoiseSuppressorProvider": (
            "roomkit_providers.pipeline.denoiser.WebRTCNoiseSuppressorProvider"
        ),
    },
)
