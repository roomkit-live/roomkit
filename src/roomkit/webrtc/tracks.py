"""Compatibility imports for browser calls. Install roomkit-providers[fastrtc]."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_voice_transport as _require_voice_transport

with _require_voice_transport("fastrtc"):
    from roomkit_providers.webrtc.tracks import (
        AsyncAudioVideoStreamHandler,
        AsyncHandler,
        AsyncStreamHandler,
        AudioCallback,
        AudioEmitType,
        AudioVideoStreamHandler,
        AudioVideoStreamHandlerImpl,
        EmitType,
        HandlerType,
        ServerToClientAudio,
        ServerToClientVideo,
        StreamHandler,
        StreamHandlerBase,
        StreamHandlerImpl,
        VideoCallback,
        VideoEmitType,
        VideoEventGenerator,
        VideoEventHandler,
        VideoNDArray,
        VideoStreamHandler,
        VideoStreamHandler_,
        VideoStreamHandlerImpl,
        logger,
    )

__all__ = [
    "AsyncAudioVideoStreamHandler",
    "AsyncHandler",
    "AsyncStreamHandler",
    "AudioCallback",
    "AudioEmitType",
    "AudioVideoStreamHandler",
    "AudioVideoStreamHandlerImpl",
    "EmitType",
    "HandlerType",
    "ServerToClientAudio",
    "ServerToClientVideo",
    "StreamHandler",
    "StreamHandlerBase",
    "StreamHandlerImpl",
    "VideoCallback",
    "VideoEmitType",
    "VideoEventGenerator",
    "VideoEventHandler",
    "VideoNDArray",
    "VideoStreamHandler",
    "VideoStreamHandlerImpl",
    "VideoStreamHandler_",
    "logger",
]

_deprecate_provider_exports(
    globals(),
    {name: "roomkit_providers.webrtc.tracks." + name for name in __all__},
)
