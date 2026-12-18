"""All string enums for RoomKit."""

from __future__ import annotations

import re
from enum import StrEnum, unique
from typing import Literal

ToolCallOutcome = Literal["served", "refused", "failed", "blocked", "unserved", "cancelled"]
"""How a tool call ended, as the channel determined it (RFC §6.4, §9.3)."""


_CHANNEL_TYPE_NAME = re.compile(r"[a-z0-9_-]+")


@unique
class ChannelType(StrEnum):
    """The kind of a channel (RFC §6.2): an open name of lowercase ASCII
    letters, digits, ``_`` and ``-``, as roomkit-rs's ``ChannelType``.

    The members are the well-known names. Any other such name is a type too,
    ``ChannelType("slack")``, read and written back as it is; a name holding
    another character is refused (``ValueError``). What a type means for its
    channels, how their senders are addressed, is the channel's declaration
    (:class:`~roomkit.channels.ChannelAddressing`), which takes a well-known
    name's defaults and an unknown name's addresses as written.
    """

    SMS = "sms"
    MMS = "mms"
    RCS = "rcs"
    EMAIL = "email"
    WHATSAPP = "whatsapp"
    WHATSAPP_PERSONAL = "whatsapp_personal"
    WEBSOCKET = "websocket"
    AI = "ai"
    VOICE = "voice"
    REALTIME_VOICE = "realtime_voice"
    REALTIME_AUDIO_VIDEO = "realtime_audio_video"
    PUSH = "push"
    IMESSAGE = "imessage"
    MESSENGER = "messenger"
    TELEGRAM = "telegram"
    TEAMS = "teams"
    DISCORD = "discord"
    BUZZ = "buzz"
    WEBHOOK = "webhook"
    VIDEO = "video"
    AUDIO_VIDEO = "audio_video"
    CONFERENCE = "conference"
    CLI = "cli"
    HOST = "host"
    SYSTEM = "system"

    @classmethod
    def _missing_(cls, value: object) -> ChannelType | None:
        """A type no member names: *value* when it is a valid name, kept so
        that the same name is the same type."""
        if not isinstance(value, str) or not _CHANNEL_TYPE_NAME.fullmatch(value):
            return None
        named = str.__new__(cls, value)
        named._name_ = value.upper()
        named._value_ = value
        cls._value2member_map_.setdefault(value, named)
        return cls(value)


@unique
class ChannelCategory(StrEnum):
    TRANSPORT = "transport"
    INTELLIGENCE = "intelligence"


@unique
class ChannelDirection(StrEnum):
    INBOUND = "inbound"
    OUTBOUND = "outbound"
    BIDIRECTIONAL = "bidirectional"


@unique
class EventDirection(StrEnum):
    """The way an event travelled (RFC §5.2): unlike a channel, an event is
    never both."""

    INBOUND = "inbound"
    OUTBOUND = "outbound"


@unique
class ChannelMediaType(StrEnum):
    TEXT = "text"
    RICH = "rich"
    MEDIA = "media"
    AUDIO = "audio"
    VIDEO = "video"
    LOCATION = "location"
    TEMPLATE = "template"


@unique
class EventType(StrEnum):
    MESSAGE = "message"
    SYSTEM = "system"
    # The application directs an agent (RFC §10.1.1): delivered to the
    # intelligence channels it addresses, never stored.
    INSTRUCTION = "instruction"
    # An event the application reports (RFC §10.1.2): what happened outside
    # the conversation, stored and shown, for the agents to judge.
    REPORT = "report"
    TYPING = "typing"
    READ_RECEIPT = "read_receipt"
    DELIVERY_RECEIPT = "delivery_receipt"
    PRESENCE = "presence"
    REACTION = "reaction"
    EDIT = "edit"
    DELETE = "delete"
    # Participant lifecycle (RFC §5.1)
    PARTICIPANT_JOINED = "participant_joined"
    PARTICIPANT_LEFT = "participant_left"
    PARTICIPANT_IDENTIFIED = "participant_identified"
    PARTICIPANT_UPDATED = "participant_updated"
    # Channel lifecycle (RFC §3.7)
    CHANNEL_ATTACHED = "channel_attached"
    CHANNEL_DETACHED = "channel_detached"
    CHANNEL_MUTED = "channel_muted"
    CHANNEL_UNMUTED = "channel_unmuted"
    CHANNEL_UPDATED = "channel_updated"
    # Side effects
    TASK_CREATED = "task_created"
    TASK_DELEGATED = "task_delegated"
    TASK_COMPLETED = "task_completed"
    OBSERVATION = "observation"
    # Tool call lifecycle
    TOOL_CALL_START = "tool_call_start"
    TOOL_CALL_END = "tool_call_end"
    # The application's instruction an agent's turn read, kept by that agent
    # alone, which its later turns replay at its place (RFC §10.1.1).
    INSTRUCTION_READ = "instruction_read"
    # Voice pipeline events
    DTMF = "dtmf"
    RECORDING_STARTED = "recording_started"
    RECORDING_STOPPED = "recording_stopped"


@unique
class EditSource(StrEnum):
    """Whose authority an edit claims (RFC §5.3, §10.3)."""

    SENDER = "sender"
    """The message's sender."""
    SYSTEM = "system"
    """The system, for example auto-moderation."""


@unique
class DeleteType(StrEnum):
    SENDER = "sender"
    SYSTEM = "system"
    ADMIN = "admin"


@unique
class EventStatus(StrEnum):
    PENDING = "pending"
    DELIVERED = "delivered"
    READ = "read"
    FAILED = "failed"
    BLOCKED = "blocked"


@unique
class Access(StrEnum):
    READ_WRITE = "read_write"
    READ_ONLY = "read_only"
    WRITE_ONLY = "write_only"
    NONE = "none"


@unique
class AgentResponsePolicy(StrEnum):
    """What an agent's own output solicits in a room (RFC §19.3.1)."""

    AGENT_CHAIN = "agent_chain"
    """Every eligible intelligence channel — agents answer each other,
    bounded by ``max_chain_depth``. The default, and the behaviour of every
    release before addressing existed."""

    ADDRESSED_ONLY = "addressed_only"
    """Only the channels an agent explicitly addressed. A room of
    independent agents, each answering the human and none the others."""


@unique
class Visibility(StrEnum):
    """Known scope keywords for an event's ``visibility`` field.

    The field is a plain ``str`` because it ALSO accepts channel ids
    (single, or a comma-separated list). These constants name only the
    well-known scope keywords so comparisons never rely on raw literals.
    """

    ALL = "all"
    NONE = "none"
    TRANSPORT = "transport"
    INTELLIGENCE = "intelligence"
    INTERNAL = "internal"


@unique
class IdentificationStatus(StrEnum):
    IDENTIFIED = "identified"
    PENDING = "pending"
    AMBIGUOUS = "ambiguous"
    UNKNOWN = "unknown"
    CHALLENGE_SENT = "challenge_sent"
    REJECTED = "rejected"


@unique
class VerificationStatus(StrEnum):
    """Whether an identified sender has proven who they are (RFC §11.7)."""

    UNVERIFIED = "unverified"
    PENDING = "pending"
    VERIFIED = "verified"
    EXPIRED = "expired"
    REVOKED = "revoked"


@unique
class VerificationRequestStatus(StrEnum):
    """Where a verification request stands (RFC §11.7.2)."""

    OPEN = "open"
    COMPLETED = "completed"
    FAILED = "failed"
    EXPIRED = "expired"
    CANCELLED = "cancelled"


@unique
class ParticipantRole(StrEnum):
    OWNER = "owner"
    AGENT = "agent"
    MEMBER = "member"
    OBSERVER = "observer"
    BOT = "bot"


@unique
class ParticipantStatus(StrEnum):
    ACTIVE = "active"
    INACTIVE = "inactive"
    LEFT = "left"
    BANNED = "banned"


@unique
class TaskStatus(StrEnum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@unique
class RoomStatus(StrEnum):
    ACTIVE = "active"
    PAUSED = "paused"
    CLOSED = "closed"
    ARCHIVED = "archived"


@unique
class HookTrigger(StrEnum):
    # Event pipeline (RFC §4.1)
    BEFORE_BROADCAST = "before_broadcast"
    AFTER_BROADCAST = "after_broadcast"
    # Event mutation (RFC §10.3) — a persisted event's stored state changed
    ON_EVENT_UPDATED = "on_event_updated"
    ON_EVENT_DELETED = "on_event_deleted"
    # Channel lifecycle (RFC §4.1)
    ON_CHANNEL_ATTACHED = "on_channel_attached"
    ON_CHANNEL_DETACHED = "on_channel_detached"
    ON_CHANNEL_MUTED = "on_channel_muted"
    ON_CHANNEL_UNMUTED = "on_channel_unmuted"
    # Room lifecycle (RFC §4.1)
    ON_ROOM_CREATED = "on_room_created"
    ON_ROOM_PAUSED = "on_room_paused"
    ON_ROOM_CLOSED = "on_room_closed"
    # Identity (RFC §7.3)
    ON_IDENTITY_AMBIGUOUS = "on_identity_ambiguous"
    ON_IDENTITY_UNKNOWN = "on_identity_unknown"
    ON_PARTICIPANT_IDENTIFIED = "on_participant_identified"
    ON_PARTICIPANT_JOINED = "on_participant_joined"
    ON_PARTICIPANT_LEFT = "on_participant_left"
    ON_PARTICIPANT_UPDATED = "on_participant_updated"
    # Identity verification (RFC §11.7)
    ON_VERIFICATION_REQUIRED = "on_verification_required"
    ON_VERIFICATION_COMPLETED = "on_verification_completed"
    ON_VERIFICATION_ENDED = "on_verification_ended"
    # Side effects
    ON_TASK_CREATED = "on_task_created"
    # Delivery status (outbound message tracking)
    ON_DELIVERY_STATUS = "on_delivery_status"
    # Proactive delivery lifecycle
    BEFORE_DELIVER = "before_deliver"
    AFTER_DELIVER = "after_deliver"
    # Error handling
    ON_ERROR = "on_error"
    # Voice (RFC §18)
    ON_SPEECH_START = "on_speech_start"
    ON_SPEECH_END = "on_speech_end"
    ON_TRANSCRIPTION = "on_transcription"
    BEFORE_TTS = "before_tts"
    AFTER_TTS = "after_tts"
    # Voice - Enhanced (RFC §19)
    ON_BARGE_IN = "on_barge_in"
    ON_TTS_CANCELLED = "on_tts_cancelled"
    ON_PARTIAL_TRANSCRIPTION = "on_partial_transcription"
    ON_VAD_SILENCE = "on_vad_silence"
    ON_VAD_AUDIO_LEVEL = "on_vad_audio_level"
    ON_INPUT_AUDIO_LEVEL = "on_input_audio_level"
    ON_OUTPUT_AUDIO_LEVEL = "on_output_audio_level"
    ON_SPEAKER_CHANGE = "on_speaker_change"
    # Session lifecycle
    ON_SESSION_STARTED = "on_session_started"
    # Voice - Pipeline
    ON_DTMF = "on_dtmf"
    ON_TURN_COMPLETE = "on_turn_complete"
    ON_TURN_INCOMPLETE = "on_turn_incomplete"
    ON_BACKCHANNEL = "on_backchannel"
    ON_RECORDING_STARTED = "on_recording_started"
    ON_RECORDING_STOPPED = "on_recording_stopped"
    # Tool execution (unified across channels)
    BEFORE_TOOL_USE = "before_tool_use"
    ON_TOOL_CALL = "on_tool_call"
    # Between two rounds of an AI channel's tool loop (can withdraw tools)
    AFTER_TOOL_ROUND = "after_tool_round"
    ON_REALTIME_TEXT_INJECTED = "on_realtime_text_injected"
    ON_REALTIME_DELEGATION = "on_realtime_delegation"
    # Human-in-the-loop (tool paused, waiting for user input)
    ON_USER_INPUT_REQUIRED = "on_user_input_required"
    # Audio bridging
    BEFORE_BRIDGE_AUDIO = "before_bridge_audio"
    # Speaking turns: whether an AI channel's agent speaks on an event (RFC §6.4)
    ON_SPEAK_DECISION = "on_speak_decision"
    # What an AI channel's agent thinks while it listens (RFC §6.4)
    ON_THOUGHT = "on_thought"
    # A discussion's speak queue changed (RFC §19.7.5)
    ON_SPEAK_QUEUE = "on_speak_queue"
    # A discussion's dispatch policy decided who takes a message (RFC §19.7.5 rule 18)
    ON_DISPATCH_DECISION = "on_dispatch_decision"
    # AI generation (pre-flight — can block or modify context)
    BEFORE_AI_GENERATION = "before_ai_generation"
    # AI Thinking/Reasoning
    ON_AI_THINKING = "on_ai_thinking"
    # AI response observability
    ON_AI_RESPONSE = "on_ai_response"
    # Protocol observability
    ON_PROTOCOL_TRACE = "on_protocol_trace"
    # Orchestration (multi-agent)
    ON_PHASE_TRANSITION = "on_phase_transition"
    ON_HANDOFF = "on_handoff"
    ON_HANDOFF_REJECTED = "on_handoff_rejected"
    # Delegation (background tasks)
    ON_TASK_DELEGATED = "on_task_delegated"
    ON_TASK_COMPLETED = "on_task_completed"
    # Status bus (multi-agent coordination)
    ON_STATUS_POSTED = "on_status_posted"
    # Video bridging
    BEFORE_BRIDGE_VIDEO = "before_bridge_video"
    # Video
    ON_VIDEO_SESSION_STARTED = "on_video_session_started"
    ON_VIDEO_SESSION_ENDED = "on_video_session_ended"
    ON_VIDEO_TRACK_ADDED = "on_video_track_added"
    ON_VIDEO_TRACK_REMOVED = "on_video_track_removed"
    ON_VISION_RESULT = "on_vision_result"
    ON_SCREEN_SHARE_STARTED = "on_screen_share_started"
    ON_SCREEN_SHARE_STOPPED = "on_screen_share_stopped"
    ON_VIDEO_DETECTION = "on_video_detection"
    # Conference (SFU orchestration). The track triggers carry the CONFERENCE_
    # prefix to stay distinct from ON_VIDEO_TRACK_ADDED/REMOVED above, which
    # describe tracks within one video session rather than publications by
    # other participants in a conference.
    ON_CONFERENCE_PARTICIPANT_JOINED = "on_conference_participant_joined"
    ON_CONFERENCE_PARTICIPANT_LEFT = "on_conference_participant_left"
    ON_CONFERENCE_TRACK_PUBLISHED = "on_conference_track_published"
    ON_CONFERENCE_TRACK_UNPUBLISHED = "on_conference_track_unpublished"
    ON_CONFERENCE_TRACK_MUTED = "on_conference_track_muted"
    ON_CONFERENCE_TRACK_UNMUTED = "on_conference_track_unmuted"
    ON_ACTIVE_SPEAKER_CHANGED = "on_active_speaker_changed"
    ON_CONNECTION_QUALITY_CHANGED = "on_connection_quality_changed"
    # Planning (agentic task tracking)
    ON_PLAN_UPDATED = "on_plan_updated"
    # Feedback (user quality ratings)
    ON_FEEDBACK = "on_feedback"


@unique
class HookExecution(StrEnum):
    SYNC = "sync"
    ASYNC = "async"
