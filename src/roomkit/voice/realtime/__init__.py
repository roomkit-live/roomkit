"""Realtime voice support for speech-to-speech AI providers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.voice.realtime.bridge import RealtimeAVBridge
from roomkit.voice.realtime.events import (
    RealtimeDelegationEvent,
    RealtimeErrorEvent,
    RealtimeSpeechEvent,
    RealtimeToolCallEvent,
    RealtimeTranscriptionEvent,
)
from roomkit.voice.realtime.injection import VoiceInjectionResult
from roomkit.voice.realtime.mock import (
    MockCall,
    MockRealtimeAudioVideoProvider,
    MockRealtimeProvider,
    MockRealtimeTransport,
)
from roomkit.voice.realtime.provider import (
    RealtimeAudioVideoProvider,
    RealtimeVideoCallback,
    RealtimeVoiceProvider,
    VoiceInfo,
)
from roomkit.voice.realtime.reasoning import (
    AgentReasoningBackend,
    AIProviderReasoningBackend,
    ReasoningBackend,
    ReasoningCutShortError,
    ReasoningOutput,
    ReasoningRequest,
    ToolCallResult,
    TranscriptLine,
    render_transcript_request,
)
from roomkit.voice.realtime.webrtc import WebRTCAnswer, WebRTCOffer

if TYPE_CHECKING:
    from roomkit.voice.realtime.fastrtc_transport import (
        FastRTCRealtimeTransport,
        mount_fastrtc_realtime,
    )
    from roomkit.voice.realtime.qwen import QwenLiveConfig, QwenLiveProvider
    from roomkit.voice.realtime.rime import RimeRealtimeConfig, RimeRealtimeProvider
    from roomkit.voice.realtime.sip_transport import SIPRealtimeTransport
    from roomkit.voice.realtime.ws_transport import WebSocketRealtimeTransport
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "FastRTCRealtimeTransport": "roomkit.voice.realtime.fastrtc_transport",
            "QwenLiveConfig": "roomkit.voice.realtime.qwen",
            "QwenLiveProvider": "roomkit.voice.realtime.qwen",
            "SIPRealtimeTransport": "roomkit.voice.realtime.sip_transport",
            "RimeRealtimeConfig": "roomkit.voice.realtime.rime",
            "RimeRealtimeProvider": "roomkit.voice.realtime.rime",
            "WebSocketRealtimeTransport": "roomkit.voice.realtime.ws_transport",
            "mount_fastrtc_realtime": "roomkit.voice.realtime.fastrtc_transport",
        },
    )

__all__ = [
    "VoiceInjectionResult",
    # ABCs
    "RealtimeAudioVideoProvider",
    "RealtimeAVBridge",
    "RealtimeVideoCallback",
    "RealtimeVoiceProvider",
    "QwenLiveConfig",
    "QwenLiveProvider",
    "RimeRealtimeConfig",
    "RimeRealtimeProvider",
    "VoiceInfo",
    # Reasoning delegation (RFC §12.4.1)
    "AgentReasoningBackend",
    "AIProviderReasoningBackend",
    "ReasoningBackend",
    "ReasoningCutShortError",
    "ReasoningOutput",
    "ReasoningRequest",
    "ToolCallResult",
    "TranscriptLine",
    "render_transcript_request",
    # Transports
    "FastRTCRealtimeTransport",
    "SIPRealtimeTransport",
    "WebRTCAnswer",
    "WebRTCOffer",
    "WebSocketRealtimeTransport",
    "mount_fastrtc_realtime",
    # Events
    "RealtimeDelegationEvent",
    "RealtimeErrorEvent",
    "RealtimeSpeechEvent",
    "RealtimeToolCallEvent",
    "RealtimeTranscriptionEvent",
    # Mocks
    "MockCall",
    "MockRealtimeAudioVideoProvider",
    "MockRealtimeProvider",
    "MockRealtimeTransport",
]


_deprecate_provider_exports(
    globals(),
    {
        "WebSocketRealtimeTransport": "roomkit_providers.voice.WebSocketRealtimeTransport",
        "RimeRealtimeConfig": "roomkit_providers.realtime.rime.RimeRealtimeConfig",
        "RimeRealtimeProvider": "roomkit_providers.realtime.rime.RimeRealtimeProvider",
        "QwenLiveConfig": "roomkit_providers.realtime.qwen.QwenLiveConfig",
        "QwenLiveProvider": "roomkit_providers.realtime.qwen.QwenLiveProvider",
        "FastRTCRealtimeTransport": "roomkit_providers.voice.FastRTCRealtimeTransport",
        "mount_fastrtc_realtime": "roomkit_providers.voice.mount_fastrtc_realtime",
        "SIPRealtimeTransport": "roomkit_providers.voice.SIPRealtimeTransport",
    },
)
