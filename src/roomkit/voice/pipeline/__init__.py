"""Audio processing pipeline for voice (RFC §12.3)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.voice.pipeline.aec import AECProvider, MockAECProvider
from roomkit.voice.pipeline.agc import AGCConfig, AGCProvider, MockAGCProvider, SimpleAGCProvider
from roomkit.voice.pipeline.backchannel import (
    ENGLISH_BACKCHANNELS,
    FRENCH_BACKCHANNELS,
    BackchannelContext,
    BackchannelDecision,
    BackchannelDetector,
    MockBackchannelDetector,
    PhraseBackchannelDetector,
)
from roomkit.voice.pipeline.config import (
    AudioFormat,
    AudioPipelineConfig,
    AudioPipelineContract,
)
from roomkit.voice.pipeline.debug_taps import PipelineDebugTaps
from roomkit.voice.pipeline.denoiser import (
    DenoiserProvider,
    MockDenoiserProvider,
    PlaybackDenoiserProvider,
)
from roomkit.voice.pipeline.diarization import (
    DiarizationProvider,
    DiarizationResult,
    MockDiarizationProvider,
)
from roomkit.voice.pipeline.dtmf import (
    DTMFDetector,
    DTMFEvent,
    DTMFRedaction,
    MockDTMFDetector,
)
from roomkit.voice.pipeline.engine import AudioPipeline
from roomkit.voice.pipeline.mixer import MixerProvider, PythonMixerProvider
from roomkit.voice.pipeline.postprocessor import AudioPostProcessor
from roomkit.voice.pipeline.recorder import (
    AudioRecorder,
    MockAudioRecorder,
    RecordingChannelMode,
    RecordingConfig,
    RecordingEncryption,
    RecordingHandle,
    RecordingMode,
    RecordingResult,
    RecordingTrigger,
    WavFileRecorder,
)
from roomkit.voice.pipeline.resampler import (
    LinearResamplerProvider,
    MockResamplerProvider,
    ResamplerProvider,
)
from roomkit.voice.pipeline.turn import (
    MockTurnDetector,
    TurnContext,
    TurnDecision,
    TurnDetector,
    TurnEntry,
)
from roomkit.voice.pipeline.vad import (
    DenoisedVADProvider,
    EnergyVADProvider,
    MockVADProvider,
    VADConfig,
    VADEvent,
    VADEventType,
    VADProvider,
)

if TYPE_CHECKING:
    from roomkit.voice.pipeline.aec.speex import SpeexAECProvider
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
    from roomkit.voice.pipeline.mixer.numpy import NumpyMixerProvider
    from roomkit.voice.pipeline.vad.sherpa_onnx import SherpaOnnxVADConfig, SherpaOnnxVADProvider
else:
    # NumpyMixerProvider loads on first use: numpy is optional.
    __getattr__ = lazy_exports(
        __name__,
        {
            "AICousticsDenoiserConfig": "roomkit.voice.pipeline.denoiser.aicoustics",
            "AICousticsDenoiserProvider": "roomkit.voice.pipeline.denoiser.aicoustics",
            "RNNoiseDenoiserProvider": "roomkit.voice.pipeline.denoiser.rnnoise",
            "SherpaOnnxDenoiserConfig": "roomkit.voice.pipeline.denoiser.sherpa_onnx",
            "SherpaOnnxDenoiserProvider": "roomkit.voice.pipeline.denoiser.sherpa_onnx",
            "SherpaOnnxVADConfig": "roomkit.voice.pipeline.vad.sherpa_onnx",
            "SherpaOnnxVADProvider": "roomkit.voice.pipeline.vad.sherpa_onnx",
            "SpeexAECProvider": "roomkit.voice.pipeline.aec.speex",
            "WebRTCNoiseSuppressorProvider": "roomkit.voice.pipeline.denoiser.webrtc",
            "NumpyMixerProvider": "roomkit.voice.pipeline.mixer.numpy",
        },
    )

__all__ = [
    # Config
    "AudioFormat",
    "AudioPipelineConfig",
    "AudioPipelineContract",
    "PipelineDebugTaps",
    # Engine
    "AudioPipeline",
    # Provider ABCs + implementations
    "MixerProvider",
    "PythonMixerProvider",
    "NumpyMixerProvider",
    "AECProvider",
    "SpeexAECProvider",
    "DenoisedVADProvider",
    "EnergyVADProvider",
    "SherpaOnnxVADConfig",
    "SherpaOnnxVADProvider",
    "AGCProvider",
    "SimpleAGCProvider",
    "AudioPostProcessor",
    "ResamplerProvider",
    "LinearResamplerProvider",
    "AudioRecorder",
    "WavFileRecorder",
    "BackchannelDetector",
    "AICousticsDenoiserConfig",
    "AICousticsDenoiserProvider",
    "DenoiserProvider",
    "RNNoiseDenoiserProvider",
    "SherpaOnnxDenoiserConfig",
    "SherpaOnnxDenoiserProvider",
    "WebRTCNoiseSuppressorProvider",
    "DiarizationProvider",
    "DTMFDetector",
    "DTMFRedaction",
    "TurnDetector",
    "VADProvider",
    # Data types
    "AGCConfig",
    "BackchannelContext",
    "BackchannelDecision",
    "DiarizationResult",
    "DTMFEvent",
    "RecordingChannelMode",
    "RecordingConfig",
    "RecordingEncryption",
    "RecordingHandle",
    "RecordingMode",
    "RecordingResult",
    "RecordingTrigger",
    "TurnContext",
    "TurnDecision",
    "TurnEntry",
    "VADConfig",
    "VADEvent",
    "VADEventType",
    # Mocks
    "MockAECProvider",
    "MockAGCProvider",
    "MockAudioRecorder",
    "MockBackchannelDetector",
    "PhraseBackchannelDetector",
    "ENGLISH_BACKCHANNELS",
    "FRENCH_BACKCHANNELS",
    "PlaybackDenoiserProvider",
    "MockDenoiserProvider",
    "MockDiarizationProvider",
    "MockDTMFDetector",
    "MockResamplerProvider",
    "MockTurnDetector",
    "MockVADProvider",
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
        "SherpaOnnxVADConfig": "roomkit_providers.pipeline.vad.SherpaOnnxVADConfig",
        "SherpaOnnxVADProvider": "roomkit_providers.pipeline.vad.SherpaOnnxVADProvider",
        "SpeexAECProvider": "roomkit_providers.pipeline.aec.SpeexAECProvider",
        "WebRTCNoiseSuppressorProvider": (
            "roomkit_providers.pipeline.denoiser.WebRTCNoiseSuppressorProvider"
        ),
    },
)
