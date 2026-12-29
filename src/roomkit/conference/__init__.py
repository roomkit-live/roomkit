"""Conference support for RoomKit (SFU orchestration).

A conference extends a Room with a multi-party real-time media session. An
external SFU routes media between human participants; RoomKit orchestrates the
conference and joins it as a bot participant to provide intelligence. RoomKit
never sits in the media path between human participants.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.conference._mock_faults import ErrorSpec, MockFaults
from roomkit.conference._mock_media import MockDelivery, MockTrackFormat, MockUtterance
from roomkit.conference.base import (
    ActiveSpeakerCallback,
    BotSessionEndedCallback,
    ConferenceBackend,
    ConnectionQualityCallback,
    ParticipantCallback,
    TrackAudioCallback,
    TrackCallback,
    TrackVideoCallback,
)
from roomkit.conference.mock import (
    INJECTABLE_EMISSIONS,
    INJECTABLE_METHODS,
    MockConferenceBackend,
    MockConferenceCall,
)
from roomkit.conference.models import (
    BotSession,
    ConferenceAccess,
    ConferenceCapability,
    ConferenceGrants,
    ConferenceInterruptionConfig,
    ConferenceInterruptionScope,
    ConferenceParticipant,
    ConferenceRealtimeConfig,
    ConferenceRecordingConfig,
    ConferenceToolHandler,
    ConferenceTrack,
    TrackKind,
)

if TYPE_CHECKING:
    from roomkit.conference.livekit import LiveKitConferenceBackend, LiveKitConfig
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "LiveKitConferenceBackend": "roomkit.conference.livekit",
            "LiveKitConfig": "roomkit.conference.livekit",
        },
    )

__all__ = [
    "ActiveSpeakerCallback",
    "BotSession",
    "BotSessionEndedCallback",
    "ConferenceBackend",
    "ConferenceAccess",
    "ConferenceCapability",
    "ConferenceGrants",
    "ConferenceInterruptionConfig",
    "ConferenceInterruptionScope",
    "ConferenceParticipant",
    "ConferenceRealtimeConfig",
    "ConferenceRecordingConfig",
    "ConferenceToolHandler",
    "ConferenceTrack",
    "ConnectionQualityCallback",
    "INJECTABLE_EMISSIONS",
    "INJECTABLE_METHODS",
    "ErrorSpec",
    "LiveKitConferenceBackend",
    "LiveKitConfig",
    "MockConferenceBackend",
    "MockConferenceCall",
    "MockDelivery",
    "MockFaults",
    "MockTrackFormat",
    "MockUtterance",
    "ParticipantCallback",
    "TrackAudioCallback",
    "TrackCallback",
    "TrackKind",
    "TrackVideoCallback",
]

_deprecate_provider_exports(
    globals(),
    {
        "LiveKitConferenceBackend": "roomkit_providers.conference.LiveKitConferenceBackend",
        "LiveKitConfig": "roomkit_providers.conference.LiveKitConfig",
    },
)
