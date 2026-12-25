"""Voice support for RoomKit (STT, TTS, streaming audio, audio pipeline)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.voice.audio_frame import AudioFrame
from roomkit.voice.backends.base import (
    AudioReceivedCallback,
    PlaybackErrors,
    SessionReadyCallback,
    VoiceBackend,
)
from roomkit.voice.base import (
    AudioChunk,
    BargeInCallback,
    SpeakerSegment,
    TranscriptionResult,
    VoiceCapability,
    VoiceSession,
    VoiceSessionState,
    speaker_label,
)
from roomkit.voice.bridge import (
    AudioBridge,
    AudioBridgeConfig,
    BridgeFrameFilter,
    BridgeFrameProcessor,
)
from roomkit.voice.capture import (
    AudioCaptureSource,
    CaptureFrameCallback,
    CaptureMark,
    CaptureSubscription,
    MockCaptureSource,
)
from roomkit.voice.duplex import DuplexPlayback, DuplexTurn
from roomkit.voice.ending import SessionEnding, SessionEndReason
from roomkit.voice.events import (
    BackchannelEvent,
    BargeInEvent,
    BridgeAudioEvent,
    DTMFDetectedEvent,
    PartialTranscriptionEvent,
    RecordingStartedEvent,
    RecordingStoppedEvent,
    SpeakerChangeEvent,
    TranscriptionEvent,
    TTSCancelledEvent,
    TurnCompleteEvent,
    TurnIncompleteEvent,
    VADAudioLevelEvent,
    VADSilenceEvent,
)
from roomkit.voice.focus import (
    AudioFocus,
    AudioFocusConfig,
    DuckingProvider,
    MockDuckingProvider,
)
from roomkit.voice.inbound import parse_voice_session
from roomkit.voice.interruption import (
    InterruptionConfig,
    InterruptionDecision,
    InterruptionHandler,
    InterruptionStrategy,
)
from roomkit.voice.pipeline import (
    AECProvider,
    AGCConfig,
    AGCProvider,
    AudioFormat,
    AudioPipeline,
    AudioPipelineConfig,
    AudioPipelineContract,
    AudioPostProcessor,
    AudioRecorder,
    BackchannelContext,
    BackchannelDecision,
    BackchannelDetector,
    DenoisedVADProvider,
    DenoiserProvider,
    DiarizationProvider,
    DiarizationResult,
    DTMFDetector,
    DTMFEvent,
    EnergyVADProvider,
    LinearResamplerProvider,
    MixerProvider,
    MockAECProvider,
    MockAGCProvider,
    MockAudioRecorder,
    MockBackchannelDetector,
    MockDenoiserProvider,
    MockDiarizationProvider,
    MockDTMFDetector,
    MockResamplerProvider,
    MockTurnDetector,
    MockVADProvider,
    PhraseBackchannelDetector,
    PlaybackDenoiserProvider,
    PythonMixerProvider,
    RecordingChannelMode,
    RecordingConfig,
    RecordingHandle,
    RecordingMode,
    RecordingResult,
    RecordingTrigger,
    ResamplerProvider,
    SimpleAGCProvider,
    TurnContext,
    TurnDecision,
    TurnDetector,
    TurnEntry,
    VADConfig,
    VADEvent,
    VADEventType,
    VADProvider,
    WavFileRecorder,
)
from roomkit.voice.speech_gate import SpeechGate
from roomkit.voice.stt.base import STTProvider
from roomkit.voice.stt.cursor import TranscriptCursor
from roomkit.voice.stt.language import STTLanguageLock
from roomkit.voice.testing import ScenarioVoiceBackend, VoiceTrace
from roomkit.voice.tts.base import TTSProvider
from roomkit.voice.tts.context import (
    ConversationTurn,
    TTSContext,
    TTSContextConfig,
    TTSContextLevel,
)
from roomkit.voice.tts.filters import (
    StripBrackets,
    StripEmoji,
    StripInternalTags,
    StripTechnicalText,
    TTSFilterChain,
    TTSStreamFilter,
)
from roomkit.voice.tts.library import CustomVoice, VoiceConsentError, VoiceLibrary
from roomkit.voice.voices import (
    DialogueTurn,
    VoiceInfo,
    check_dialogue,
    dialogue_transcript,
    filter_voices,
)
from roomkit.voice.wake import (
    WakeWord,
    WakeWordDetection,
    WakeWordDetector,
    WakeWordListener,
)

if TYPE_CHECKING:
    from roomkit.voice.auth import AuthCallback, auth_context
    from roomkit.voice.capture.local import LocalMicSource
    from roomkit.voice.pipeline.aec.speex import SpeexAECProvider
    from roomkit.voice.pipeline.denoiser.rnnoise import RNNoiseDenoiserProvider
    from roomkit.voice.pipeline.denoiser.sherpa_onnx import (
        SherpaOnnxDenoiserConfig,
        SherpaOnnxDenoiserProvider,
    )
    from roomkit.voice.pipeline.denoiser.webrtc import WebRTCNoiseSuppressorProvider
    from roomkit.voice.pipeline.mixer.numpy import NumpyMixerProvider
    from roomkit.voice.pipeline.vad.sherpa_onnx import SherpaOnnxVADConfig, SherpaOnnxVADProvider
    from roomkit.voice.wake.sherpa_onnx import SherpaOnnxWakeWordConfig, SherpaOnnxWakeWordDetector
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "LocalMicSource": "roomkit.voice.capture.local",
            "RNNoiseDenoiserProvider": "roomkit.voice.pipeline.denoiser.rnnoise",
            "SherpaOnnxDenoiserConfig": "roomkit.voice.pipeline.denoiser.sherpa_onnx",
            "SherpaOnnxDenoiserProvider": "roomkit.voice.pipeline.denoiser.sherpa_onnx",
            "SherpaOnnxVADConfig": "roomkit.voice.pipeline.vad.sherpa_onnx",
            "SherpaOnnxVADProvider": "roomkit.voice.pipeline.vad.sherpa_onnx",
            "SherpaOnnxWakeWordConfig": "roomkit.voice.wake.sherpa_onnx",
            "SherpaOnnxWakeWordDetector": "roomkit.voice.wake.sherpa_onnx",
            "SpeexAECProvider": "roomkit.voice.pipeline.aec.speex",
            "WebRTCNoiseSuppressorProvider": "roomkit.voice.pipeline.denoiser.webrtc",
            "AuthCallback": "roomkit.voice.auth",
            "NumpyMixerProvider": "roomkit.voice.pipeline.mixer.numpy",
            "auth_context": "roomkit.voice.auth",
        },
    )

__all__ = [
    # Bridge
    "AudioBridge",
    "AudioBridgeConfig",
    "BridgeFrameFilter",
    "BridgeFrameProcessor",
    # Capture sources
    "AudioCaptureSource",
    "CaptureFrameCallback",
    "CaptureMark",
    "CaptureSubscription",
    "LocalMicSource",
    "MockCaptureSource",
    # Audio focus
    "AudioFocus",
    "AudioFocusConfig",
    "DuckingProvider",
    "MockDuckingProvider",
    # Wake words
    "SherpaOnnxWakeWordConfig",
    "SherpaOnnxWakeWordDetector",
    "WakeWord",
    "WakeWordDetection",
    "WakeWordDetector",
    "WakeWordListener",
    # Base types
    "AudioChunk",
    "AudioFrame",
    "SpeechGate",
    "SessionEndReason",
    "SessionEnding",
    "SpeakerSegment",
    "TranscriptionResult",
    "DuplexPlayback",
    "DuplexTurn",
    "TranscriptCursor",
    "VoiceBackend",
    "PlaybackErrors",
    "VoiceCapability",
    "VoiceSession",
    "VoiceSessionState",
    "speaker_label",
    # Transport authentication
    "AuthCallback",
    "auth_context",
    # Callback types
    "AudioReceivedCallback",
    "BargeInCallback",
    "SessionReadyCallback",
    # Event types
    "BackchannelEvent",
    "BargeInEvent",
    "BridgeAudioEvent",
    "DTMFDetectedEvent",
    "PartialTranscriptionEvent",
    "TranscriptionEvent",
    "RecordingStartedEvent",
    "RecordingStoppedEvent",
    "SpeakerChangeEvent",
    "TTSCancelledEvent",
    "TurnCompleteEvent",
    "TurnIncompleteEvent",
    "VADAudioLevelEvent",
    "VADSilenceEvent",
    # Pipeline config
    "AudioFormat",
    "AudioPipeline",
    "AudioPipelineConfig",
    "AudioPipelineContract",
    "ResamplerProvider",
    "LinearResamplerProvider",
    # Provider ABCs + implementations
    "AECProvider",
    "SpeexAECProvider",
    "DenoisedVADProvider",
    "EnergyVADProvider",
    "SherpaOnnxVADConfig",
    "SherpaOnnxVADProvider",
    "AGCProvider",
    "SimpleAGCProvider",
    "AudioPostProcessor",
    "AudioRecorder",
    "WavFileRecorder",
    "BackchannelDetector",
    "DenoiserProvider",
    "RNNoiseDenoiserProvider",
    "SherpaOnnxDenoiserConfig",
    "SherpaOnnxDenoiserProvider",
    "WebRTCNoiseSuppressorProvider",
    "DiarizationProvider",
    "DTMFDetector",
    "MixerProvider",
    "NumpyMixerProvider",
    "PythonMixerProvider",
    "TurnDetector",
    "VADProvider",
    # Test bench
    "ScenarioVoiceBackend",
    "VoiceTrace",
    # Data types
    "AGCConfig",
    "BackchannelContext",
    "BackchannelDecision",
    "DiarizationResult",
    "DTMFEvent",
    "RecordingChannelMode",
    "RecordingConfig",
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
    # Interruption
    "InterruptionConfig",
    "InterruptionDecision",
    "InterruptionHandler",
    "InterruptionStrategy",
    # Pipeline mocks
    "MockAECProvider",
    "MockAGCProvider",
    "MockAudioRecorder",
    "MockBackchannelDetector",
    "PhraseBackchannelDetector",
    "PlaybackDenoiserProvider",
    "MockDenoiserProvider",
    "MockDiarizationProvider",
    "MockDTMFDetector",
    "MockResamplerProvider",
    "MockTurnDetector",
    "MockVADProvider",
    # Inbound helpers
    "parse_voice_session",
    # Providers
    "STTLanguageLock",
    "STTProvider",
    "TTSProvider",
    # Custom voices (RFC §12.2.4)
    "CustomVoice",
    "VoiceConsentError",
    "VoiceLibrary",
    # Voices (RFC §12.2)
    "DialogueTurn",
    "VoiceInfo",
    "check_dialogue",
    "dialogue_transcript",
    "filter_voices",
    # TTS conversation context
    "ConversationTurn",
    "TTSContext",
    "TTSContextConfig",
    "TTSContextLevel",
    # TTS filters
    "StripBrackets",
    "StripEmoji",
    "TTSFilterChain",
    "StripInternalTags",
    "StripTechnicalText",
    "TTSStreamFilter",
]


# Optional providers (lazy imports to avoid requiring dependencies)


def get_deepgram_provider() -> type:
    """Get the native DeepgramSTTProvider class (requires roomkit-providers>=0.9.0)."""
    from roomkit.voice.stt.deepgram import DeepgramSTTProvider

    return DeepgramSTTProvider


def get_deepgram_config() -> type:
    """Get DeepgramConfig class."""
    from roomkit.voice.stt.deepgram import DeepgramConfig

    return DeepgramConfig


def get_elevenlabs_provider() -> type:
    """Get ElevenLabsTTSProvider class (requires roomkit-providers)."""
    from roomkit.voice.tts.elevenlabs import ElevenLabsTTSProvider

    return ElevenLabsTTSProvider


def get_elevenlabs_config() -> type:
    """Get ElevenLabsConfig class."""
    from roomkit.voice.tts.elevenlabs import ElevenLabsConfig

    return ElevenLabsConfig


def get_gemini_transcribe_provider() -> type:
    """Get GeminiTranscribeProvider class (requires roomkit-providers)."""
    from roomkit.voice.stt.gemini_transcribe import GeminiTranscribeProvider

    return GeminiTranscribeProvider


def get_gemini_transcribe_config() -> type:
    """Get GeminiTranscribeConfig class."""
    from roomkit.voice.stt.gemini_transcribe import GeminiTranscribeConfig

    return GeminiTranscribeConfig


def get_gradium_stt_provider() -> type:
    """Get GradiumSTTProvider class (requires roomkit-providers)."""
    from roomkit.voice.stt.gradium import GradiumSTTProvider

    return GradiumSTTProvider


def get_gradium_stt_config() -> type:
    """Get GradiumSTTConfig class."""
    from roomkit.voice.stt.gradium import GradiumSTTConfig

    return GradiumSTTConfig


def get_meta_stt_provider() -> type:
    """Get the native Meta STT provider (requires roomkit-providers>=0.8.0)."""
    from roomkit.voice.stt.meta import MetaSTTProvider

    return MetaSTTProvider


def get_meta_stt_config() -> type:
    """Get MetaSTTConfig class."""
    from roomkit.voice.stt.meta import MetaSTTConfig

    return MetaSTTConfig


def get_voxtral_stt_provider() -> type:
    """Get VoxtralSTTProvider class for Mistral Voxtral (requires roomkit-providers)."""
    from roomkit.voice.stt.voxtral import VoxtralSTTProvider

    return VoxtralSTTProvider


def get_voxtral_stt_config() -> type:
    """Get VoxtralSTTConfig class."""
    from roomkit.voice.stt.voxtral import VoxtralSTTConfig

    return VoxtralSTTConfig


def get_azure_mai_stt_provider() -> type:
    """Get AzureMAISTTProvider class for MAI-Transcribe (requires roomkit-providers)."""
    from roomkit.voice.stt.azure_mai import AzureMAISTTProvider

    return AzureMAISTTProvider


def get_azure_mai_stt_config() -> type:
    """Get AzureMAISTTConfig class."""
    from roomkit.voice.stt.azure_mai import AzureMAISTTConfig

    return AzureMAISTTConfig


def get_gradium_tts_provider() -> type:
    """Get GradiumTTSProvider class (requires roomkit-providers)."""
    from roomkit.voice.tts.gradium import GradiumTTSProvider

    return GradiumTTSProvider


def get_gradium_tts_config() -> type:
    """Get GradiumTTSConfig class."""
    from roomkit.voice.tts.gradium import GradiumTTSConfig

    return GradiumTTSConfig


def get_local_audio_backend() -> type:
    """Get LocalAudioBackend class (requires sounddevice, numpy)."""
    from roomkit.voice.backends.local import LocalAudioBackend

    return LocalAudioBackend


def get_rtp_backend() -> type:
    """Get RTPVoiceBackend class (requires aiortp)."""
    from roomkit.voice.backends.rtp import RTPVoiceBackend

    return RTPVoiceBackend


def get_sip_backend() -> type:
    """Get SIPVoiceBackend class (requires aiosipua[rtp])."""
    from roomkit.voice.backends.sip import SIPVoiceBackend

    return SIPVoiceBackend


def get_fastrtc_backend() -> type:
    """Get FastRTCVoiceBackend class (requires the fastrtc extra)."""
    from roomkit.voice.backends.fastrtc import FastRTCVoiceBackend

    return FastRTCVoiceBackend


def get_mount_fastrtc_voice() -> Any:
    """Get mount_fastrtc_voice function (requires the fastrtc extra)."""
    from roomkit.voice.backends.fastrtc import mount_fastrtc_voice

    return mount_fastrtc_voice


def get_sherpa_onnx_stt_provider() -> type:
    """Get SherpaOnnxSTTProvider class (requires roomkit-providers)."""
    from roomkit_providers.stt.sherpa_onnx import SherpaOnnxSTTProvider

    return SherpaOnnxSTTProvider


def get_sherpa_onnx_stt_config() -> type:
    """Get SherpaOnnxSTTConfig class."""
    from roomkit_providers.stt.sherpa_onnx import SherpaOnnxSTTConfig

    return SherpaOnnxSTTConfig


def get_sherpa_onnx_tts_provider() -> type:
    """Get SherpaOnnxTTSProvider class (requires roomkit-providers)."""
    from roomkit.voice.tts.sherpa_onnx import SherpaOnnxTTSProvider

    return SherpaOnnxTTSProvider


def get_sherpa_onnx_tts_config() -> type:
    """Get SherpaOnnxTTSConfig class."""
    from roomkit.voice.tts.sherpa_onnx import SherpaOnnxTTSConfig

    return SherpaOnnxTTSConfig


def get_qwen3_tts_provider() -> type:
    """Get Qwen3TTSProvider class (requires qwen-tts)."""
    from roomkit.voice.tts.qwen3 import Qwen3TTSProvider

    return Qwen3TTSProvider


def get_qwen3_tts_config() -> type:
    """Get Qwen3TTSConfig class."""
    from roomkit.voice.tts.qwen3 import Qwen3TTSConfig

    return Qwen3TTSConfig


def get_qwen3_voice_clone_config() -> type:
    """Get VoiceCloneConfig class for Qwen3-TTS."""
    from roomkit.voice.tts.qwen3 import VoiceCloneConfig

    return VoiceCloneConfig


def get_qwen3_asr_provider() -> type:
    """Get the native Sherpa-ONNX provider for Qwen3-ASR."""
    from roomkit.voice.stt.qwen3 import Qwen3ASRProvider

    return Qwen3ASRProvider


def get_qwen3_asr_config() -> type:
    """Get the config class for from_local_model("qwen3-asr-0.6b-int8")."""
    from roomkit.voice.stt.qwen3 import Qwen3ASRConfig

    return Qwen3ASRConfig


def get_neutts_provider() -> type:
    """Get the NeuTTS Mini provider class."""
    from roomkit.voice.tts.neutts import NeuTTSProvider

    return NeuTTSProvider


def get_neutts_config() -> type:
    """Get NeuTTSConfig class."""
    from roomkit.voice.tts.neutts import NeuTTSConfig

    return NeuTTSConfig


def get_vui_tts_provider() -> type:
    """Get VuiTTSProvider class (requires vui-tts, Python 3.12)."""
    from roomkit.voice.tts.vui import VuiTTSProvider

    return VuiTTSProvider


def get_vui_tts_config() -> type:
    """Get VuiTTSConfig class."""
    from roomkit.voice.tts.vui import VuiTTSConfig

    return VuiTTSConfig


def get_vui_voice() -> type:
    """Get VuiVoice class for Vui Nano."""
    from roomkit.voice.tts.vui import VuiVoice

    return VuiVoice


def get_fluxions_tts_provider() -> type:
    """Get FluxionsTTSProvider class for Vui hosted by fluxions.ai."""
    from roomkit.voice.tts.fluxions import FluxionsTTSProvider

    return FluxionsTTSProvider


def get_fluxions_tts_config() -> type:
    """Get FluxionsTTSConfig class."""
    from roomkit.voice.tts.fluxions import FluxionsTTSConfig

    return FluxionsTTSConfig


def get_azure_speech_tts_provider() -> type:
    """Get AzureSpeechTTSProvider class for MAI-Voice and Azure voices."""
    from roomkit.voice.tts.azure_speech import AzureSpeechTTSProvider

    return AzureSpeechTTSProvider


def get_azure_speech_tts_config() -> type:
    """Get AzureSpeechTTSConfig class."""
    from roomkit.voice.tts.azure_speech import AzureSpeechTTSConfig

    return AzureSpeechTTSConfig


def get_fish_audio_tts_provider() -> type:
    """Get FishAudioTTSProvider class, Drama 3 and the S2 family (requires msgpack)."""
    from roomkit.voice.tts.fish_audio import FishAudioTTSProvider

    return FishAudioTTSProvider


def get_fish_audio_tts_config() -> type:
    """Get FishAudioTTSConfig class."""
    from roomkit.voice.tts.fish_audio import FishAudioTTSConfig

    return FishAudioTTSConfig


def get_pocket_tts_provider() -> type:
    """Get PocketTTSProvider class (requires roomkit-providers)."""
    from roomkit.voice.tts.pocket import PocketTTSProvider

    return PocketTTSProvider


def get_pocket_tts_config() -> type:
    """Get PocketTTSConfig class."""
    from roomkit.voice.tts.pocket import PocketTTSConfig

    return PocketTTSConfig


def get_voxtral_tts_provider() -> type:
    """Get VoxtralTTSProvider class for Mistral Voxtral Speech 3."""
    from roomkit.voice.tts.voxtral import VoxtralTTSProvider

    return VoxtralTTSProvider


def get_voxtral_tts_config() -> type:
    """Get VoxtralTTSConfig class."""
    from roomkit.voice.tts.voxtral import VoxtralTTSConfig

    return VoxtralTTSConfig


def get_phonon_tts_provider() -> type:
    """Get PhononTTSProvider class (requires roomkit-providers)."""
    from roomkit.voice.tts.phonon import PhononTTSProvider

    return PhononTTSProvider


def get_phonon_tts_config() -> type:
    """Get PhononTTSConfig class."""
    from roomkit.voice.tts.phonon import PhononTTSConfig

    return PhononTTSConfig


def get_grok_tts_provider() -> type:
    """Get GrokTTSProvider class (requires websockets)."""
    from roomkit.voice.tts.grok import GrokTTSProvider

    return GrokTTSProvider


def get_grok_tts_config() -> type:
    """Get GrokTTSConfig class."""
    from roomkit.voice.tts.grok import GrokTTSConfig

    return GrokTTSConfig


def get_gemini_tts_provider() -> type:
    """Get GeminiTTSProvider class (requires roomkit-providers)."""
    from roomkit.voice.tts.gemini import GeminiTTSProvider

    return GeminiTTSProvider


def get_gemini_tts_config() -> type:
    """Get GeminiTTSConfig class."""
    from roomkit.voice.tts.gemini import GeminiTTSConfig

    return GeminiTTSConfig


def get_gemini_voice_library() -> type:
    """Get GeminiVoiceLibrary class (requires roomkit-providers)."""
    from roomkit.voice.tts.gemini_library import GeminiVoiceLibrary

    return GeminiVoiceLibrary


def get_gemini_voice_library_config() -> type:
    """Get GeminiVoiceLibraryConfig class."""
    from roomkit.voice.tts.gemini_library import GeminiVoiceLibraryConfig

    return GeminiVoiceLibraryConfig


def get_openai_realtime_provider() -> type:
    """Get OpenAIRealtimeProvider class (requires openai, websockets)."""
    from roomkit.providers.openai.realtime import OpenAIRealtimeProvider

    return OpenAIRealtimeProvider


def get_xai_realtime_provider() -> type:
    """Get XAIRealtimeProvider class (requires websockets)."""
    from roomkit.providers.xai.realtime import XAIRealtimeProvider

    return XAIRealtimeProvider


def get_xai_realtime_config() -> type:
    """Get XAIRealtimeConfig class."""
    from roomkit.providers.xai.config import XAIRealtimeConfig

    return XAIRealtimeConfig


def get_gemini_live_provider() -> type:
    """Get GeminiLiveProvider class (requires google-genai)."""
    from roomkit.providers.gemini.realtime import GeminiLiveProvider

    return GeminiLiveProvider


def get_websocket_realtime_transport() -> type:
    """Get WebSocketRealtimeTransport class (requires websockets)."""
    from roomkit.voice.realtime.ws_transport import WebSocketRealtimeTransport

    return WebSocketRealtimeTransport


def get_buzz_huddle_backend() -> type:
    """Get BuzzHuddleBackend class (requires buzzkit — pip install roomkit-providers[buzz])."""
    from roomkit.voice.backends.buzz_huddle import BuzzHuddleBackend

    return BuzzHuddleBackend


def get_local_audio_transport() -> type:
    """Get LocalAudioBackend class (requires sounddevice, numpy).

    LocalAudioTransport was merged into LocalAudioBackend — this
    function now returns the unified backend which supports both
    the VoiceChannel (connect/start_listening) and RealtimeVoiceChannel
    (accept) paths.
    """
    from roomkit.voice.backends.local import LocalAudioBackend

    return LocalAudioBackend


def get_fastrtc_realtime_transport() -> type:
    """Get FastRTCRealtimeTransport class (requires the fastrtc extra)."""
    from roomkit.voice.realtime.fastrtc_transport import FastRTCRealtimeTransport

    return FastRTCRealtimeTransport


def get_rnnoise_denoiser_provider() -> type:
    """Get RNNoiseDenoiserProvider class (requires librnnoise system library)."""
    from roomkit.voice.pipeline.denoiser.rnnoise import RNNoiseDenoiserProvider

    return RNNoiseDenoiserProvider


def get_sherpa_onnx_denoiser_provider() -> type:
    """Get SherpaOnnxDenoiserProvider class (requires sherpa-onnx)."""
    from roomkit.voice.pipeline.denoiser.sherpa_onnx import SherpaOnnxDenoiserProvider

    return SherpaOnnxDenoiserProvider


def get_sherpa_onnx_denoiser_config() -> type:
    """Get SherpaOnnxDenoiserConfig class."""
    from roomkit.voice.pipeline.denoiser.sherpa_onnx import SherpaOnnxDenoiserConfig

    return SherpaOnnxDenoiserConfig


def get_sherpa_onnx_vad_provider() -> type:
    """Get SherpaOnnxVADProvider class (requires sherpa-onnx)."""
    from roomkit.voice.pipeline.vad.sherpa_onnx import SherpaOnnxVADProvider

    return SherpaOnnxVADProvider


def get_sherpa_onnx_vad_config() -> type:
    """Get SherpaOnnxVADConfig class."""
    from roomkit.voice.pipeline.vad.sherpa_onnx import SherpaOnnxVADConfig

    return SherpaOnnxVADConfig


def get_speex_aec_provider() -> type:
    """Get SpeexAECProvider class (requires libspeexdsp system library)."""
    from roomkit.voice.pipeline.aec.speex import SpeexAECProvider

    return SpeexAECProvider


def get_mount_fastrtc_realtime() -> Any:
    """Get mount_fastrtc_realtime function (requires the fastrtc extra)."""
    from roomkit.voice.realtime.fastrtc_transport import mount_fastrtc_realtime

    return mount_fastrtc_realtime


def get_webtransport_backend() -> type:
    """Get WebTransportBackend class (requires aioquic)."""
    from roomkit.voice.backends.webtransport import WebTransportBackend

    return WebTransportBackend


_deprecate_provider_exports(
    globals(),
    {
        "LocalMicSource": "roomkit_providers.local_audio.LocalMicSource",
        "RNNoiseDenoiserProvider": "roomkit_providers.pipeline.denoiser.RNNoiseDenoiserProvider",
        "SherpaOnnxDenoiserConfig": "roomkit_providers.pipeline.denoiser.SherpaOnnxDenoiserConfig",
        "SherpaOnnxDenoiserProvider": (
            "roomkit_providers.pipeline.denoiser.SherpaOnnxDenoiserProvider"
        ),
        "SherpaOnnxVADConfig": "roomkit_providers.pipeline.vad.SherpaOnnxVADConfig",
        "SherpaOnnxVADProvider": "roomkit_providers.pipeline.vad.SherpaOnnxVADProvider",
        "SherpaOnnxWakeWordConfig": "roomkit_providers.pipeline.wake.SherpaOnnxWakeWordConfig",
        "SherpaOnnxWakeWordDetector": "roomkit_providers.pipeline.wake.SherpaOnnxWakeWordDetector",
        "SpeexAECProvider": "roomkit_providers.pipeline.aec.SpeexAECProvider",
        "WebRTCNoiseSuppressorProvider": (
            "roomkit_providers.pipeline.denoiser.WebRTCNoiseSuppressorProvider"
        ),
    },
)
