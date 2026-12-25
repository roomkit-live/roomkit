"""Compatibility imports for browser calls. Install roomkit-providers[fastrtc]."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_voice_transport as _require_voice_transport

with _require_voice_transport("fastrtc"):
    from roomkit_providers.webrtc.utils import (
        AUDIO_PTIME,
        AdditionalOutputs,
        AudioChunk,
        CloseStream,
        Context,
        DataChannel,
        RTCConfigurationCallable,
        Warning,
        WebRTCData,
        WebRTCError,
        WebRTCModel,
        aggregate_bytes_to_16bit,
        async_aggregate_bytes_to_16bit,
        audio_to_float32,
        audio_to_int16,
        create_message,
        current_channel,
        current_context,
        get_current_context,
        logger,
        player_worker_decode,
        split_output,
        wait_for_item,
        webrtc_error_handler,
    )

__all__ = [
    "AUDIO_PTIME",
    "AdditionalOutputs",
    "AudioChunk",
    "CloseStream",
    "Context",
    "DataChannel",
    "RTCConfigurationCallable",
    "Warning",
    "WebRTCData",
    "WebRTCError",
    "WebRTCModel",
    "aggregate_bytes_to_16bit",
    "async_aggregate_bytes_to_16bit",
    "audio_to_float32",
    "audio_to_int16",
    "create_message",
    "current_channel",
    "current_context",
    "get_current_context",
    "logger",
    "player_worker_decode",
    "split_output",
    "wait_for_item",
    "webrtc_error_handler",
]

_deprecate_provider_exports(
    globals(),
    {name: "roomkit_providers.webrtc.utils." + name for name in __all__},
)
