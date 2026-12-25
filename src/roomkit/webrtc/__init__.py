"""Compatibility imports for browser calls. Install roomkit-providers[fastrtc]."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_voice_transport as _require_voice_transport

with _require_voice_transport("fastrtc"):
    from roomkit_providers.webrtc import (
        AdditionalOutputs,
        AsyncAudioVideoStreamHandler,
        AsyncStreamHandler,
        AudioEmitType,
        AudioVideoStreamHandler,
        CloseStream,
        Stream,
        StreamHandler,
        UIArgs,
        VideoEmitType,
        VideoStreamHandler,
        WebRTCData,
        WebRTCError,
        WebSocketHandler,
        current_context,
        get_current_context,
    )

__all__ = [
    "Stream",
    "UIArgs",
    "StreamHandler",
    "AsyncStreamHandler",
    "AudioVideoStreamHandler",
    "AsyncAudioVideoStreamHandler",
    "VideoStreamHandler",
    "AudioEmitType",
    "VideoEmitType",
    "AdditionalOutputs",
    "CloseStream",
    "WebRTCData",
    "WebRTCError",
    "current_context",
    "get_current_context",
    "WebSocketHandler",
]

_deprecate_provider_exports(
    globals(),
    {name: "roomkit_providers.webrtc." + name for name in __all__},
)
