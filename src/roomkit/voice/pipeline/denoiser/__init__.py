"""Audio denoiser providers."""

from roomkit.voice.pipeline.denoiser.aicoustics import (
    AICousticsDenoiserConfig,
    AICousticsDenoiserProvider,
)
from roomkit.voice.pipeline.denoiser.base import DenoiserProvider
from roomkit.voice.pipeline.denoiser.mock import MockDenoiserProvider
from roomkit.voice.pipeline.denoiser.playback import PlaybackDenoiserProvider
from roomkit.voice.pipeline.denoiser.rnnoise import RNNoiseDenoiserProvider
from roomkit.voice.pipeline.denoiser.sherpa_onnx import (
    SherpaOnnxDenoiserConfig,
    SherpaOnnxDenoiserProvider,
)
from roomkit.voice.pipeline.denoiser.webrtc import WebRTCNoiseSuppressorProvider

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
