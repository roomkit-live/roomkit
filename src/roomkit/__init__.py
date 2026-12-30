"""RoomKit - Pure async Python library for multi-channel conversations."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._version import __version__
from roomkit.channels import (
    TOOL_FIND_TOOLS,
    TOOL_LIST_TOOLS,
    TOOL_SEARCH_INFRA_TOOL_NAMES,
    TURN_NOTES_HEADER,
    BuzzChannel,
    DiscordChannel,
    EmailChannel,
    HTTPChannel,
    IMessageChannel,
    MessengerChannel,
    RCSChannel,
    SMSChannel,
    TeamsChannel,
    TelegramChannel,
    WhatsAppChannel,
    WhatsAppPersonalChannel,
    add_turn_note,
    split_turn_notes,
)
from roomkit.channels._acp_context import ACPContextContributor, acp_event_text
from roomkit.channels._acp_sessions import MCPServersForRoom
from roomkit.channels._ai_router import AIRouter, FallbackRouter, RouteReason, RouteRequest
from roomkit.channels._author_images import AttachedMedia, MediaResolver
from roomkit.channels._turn_config import AIChannelTurnConfig
from roomkit.channels.acp import ACPChannel
from roomkit.channels.acp_transport import (
    ACPSessionInvalidatedError,
    ACPTransport,
    StdioACPTransport,
)
from roomkit.channels.addressing import Addressing, ChannelAddressing, addressing_of
from roomkit.channels.agent import Agent
from roomkit.channels.ai import AIChannel, EmptyEventDescriber
from roomkit.channels.av import AudioVideoChannel
from roomkit.channels.base import (
    Channel,
    FrameworkAwareChannel,
    RealtimeModelHost,
    hosts_realtime_model,
)
from roomkit.channels.cli import CLIChannel
from roomkit.channels.conference import (
    CONFERENCE_ADDRESS_KEYS,
    CONFERENCE_METADATA_KEY,
    CONFERENCE_UNASSERTED_METADATA_KEY,
    ConferenceBargeIn,
    ConferenceChannel,
    ConferenceRecordingStarted,
    ConferenceRecordingStopped,
    ConferenceTranscription,
    UtteranceTiming,
)
from roomkit.channels.declared import DeclaredChannel
from roomkit.channels.host import HostChannel
from roomkit.channels.realtime_av import RealtimeAudioVideoChannel
from roomkit.channels.realtime_voice import RealtimeVoiceChannel, get_current_voice_session
from roomkit.channels.realtime_voice import ToolHandler as ToolHandler
from roomkit.channels.skill_script_tool import RunSkillScriptTool
from roomkit.channels.transport import TransportChannel
from roomkit.channels.video import VideoChannel
from roomkit.channels.voice import VoiceChannel
from roomkit.channels.websocket import WebSocketChannel
from roomkit.classifiers import (
    Answers,
    ChoiceAnswer,
    ChoiceQuestion,
    Classifier,
    ClassifierError,
    LLMClassifier,
    MockClassifier,
    ScoreAnswer,
    ScoreQuestion,
    YesNoAnswer,
    YesNoQuestion,
)
from roomkit.conference import (
    BotSession,
    ConferenceAccess,
    ConferenceBackend,
    ConferenceCapability,
    ConferenceGrants,
    ConferenceInterruptionConfig,
    ConferenceInterruptionScope,
    ConferenceParticipant,
    ConferenceRealtimeConfig,
    ConferenceRecordingConfig,
    ConferenceToolHandler,
    ConferenceTrack,
    MockConferenceBackend,
    MockDelivery,
    MockFaults,
    MockTrackFormat,
    MockUtterance,
    TrackKind,
)
from roomkit.core.delivery import (
    DeliveryContext,
    DeliveryStrategy,
    Immediate,
    Queued,
    WaitForIdle,
)
from roomkit.core.exceptions import (
    AddressLinkedError,
    ChangeRefusedError,
    ChannelRefusalError,
    ConferenceAlreadyAttachedError,
    ConferenceCapabilityError,
    ConferenceCloseError,
    EventIndexTakenError,
    EventNotFoundError,
    HumanInputRejectedError,
    IdempotencyKeyTakenError,
    KitClosedError,
    NoRecipientError,
    ParticipantExistsError,
    ParticipantNotAdmittedError,
    ProviderDeliveryError,
    ReentrantCallError,
    ReentryLoopCapError,
    RemoteTurnError,
    RoomAlreadyExistsError,
    RoomNotAttachedError,
    ShutdownCancelledError,
    TaskCutShortError,
    TaskNotFoundError,
    TaskTurnFailedError,
    ToolFailedError,
    ToolNameCollisionError,
    ToolRefusedError,
    ToolTimeoutError,
    TransitionRefusedError,
    TurnCutShortError,
    TurnLinkError,
    UnservedToolCallError,
    VerificationRefusedError,
    VoiceSessionEndedError,
)
from roomkit.core.framework import (
    ChannelAlreadyRegisteredError,
    ChannelNotFoundError,
    ChannelNotRegisteredError,
    IdentityNotFoundError,
    ParticipantNotFoundError,
    ProcessTimeoutError,
    RoomClosedError,
    RoomKit,
    RoomKitError,
    RoomNotFoundError,
    SourceAlreadyAttachedError,
    SourceNotFoundError,
    VoiceBackendNotConfiguredError,
    VoiceNotConfiguredError,
)
from roomkit.core.hooks import TURN_TRIGGERS, HookEngine, HookRegistration
from roomkit.core.inbound_router import DefaultInboundRoomRouter, InboundRoomRouter
from roomkit.core.locks import InMemoryLockManager, RoomLockManager, track_host_room_lock
from roomkit.core.visibility import visibility_allows, visible_events
from roomkit.delivery import (
    DeliveryBackend,
    DeliveryItem,
    DeliveryItemStatus,
    InMemoryDeliveryBackend,
)
from roomkit.memory import MemoryProvider, MemoryResult, TurnFootprint
from roomkit.models.channel import (
    AgentIdentity,
    ChannelBinding,
    ChannelCapabilities,
    ChannelDeclaration,
    ChannelOutput,
)
from roomkit.models.context import RoomContext
from roomkit.models.delivery import (
    SUPERSEDED,
    DeliveryError,
    DeliveryHandle,
    DeliveryOutcome,
    DeliveryResult,
    DeliveryStatus,
    EventReport,
    InboundMessage,
    InboundResult,
    ProviderResult,
)
from roomkit.models.enums import (
    Access,
    AgentResponsePolicy,
    ChannelCategory,
    ChannelType,
    EventDirection,
    EventStatus,
    EventType,
    HookExecution,
    HookTrigger,
    RoomStatus,
    ToolCallOutcome,
    VerificationRequestStatus,
    VerificationStatus,
    Visibility,
)
from roomkit.models.event import (
    EventSource,
    RoomEvent,
    TextContent,
    ThreadSummary,
    ToolCallContent,
    refuse_too_deep,
)
from roomkit.models.framework_event import FrameworkEvent
from roomkit.models.hook import HookResult, InjectedEvent
from roomkit.models.participant import Participant
from roomkit.models.pending_input import PendingInput, PendingInputEvent, PendingInputStatus
from roomkit.models.plan_event import PlanUpdatedEvent
from roomkit.models.response_metadata import ResponseMetadata
from roomkit.models.room import Room, RoomTimers
from roomkit.models.session_event import SessionStartedEvent
from roomkit.models.store_filter import (
    EventFilter,
    PersistencePolicy,
    RoomFilter,
    received_events,
)
from roomkit.models.thinking_event import ThinkingEvent
from roomkit.models.tool_call import (
    RESPONSE_SEGMENT_SEPARATOR,
    AfterResponseCallback,
    AIGenerationEvent,
    AIResponseEvent,
    BeforeGenerationCallback,
    ContinuationPolicy,
    DeclaredTool,
    ToolCallCallback,
    ToolCallEvent,
    ToolCallObserver,
    ToolCallVerdict,
    ToolRoundEvent,
    response_transcript,
)
from roomkit.models.verification import Verification, VerificationPolicy, VerificationRequest
from roomkit.models.voice_delivery import VoiceDeliveryRecord
from roomkit.observations import ModelObservation, ObservationPolicy, ObservationRequest
from roomkit.orchestration import (
    HANDOFF_TOOL,
    SUBMIT_RESULT,
    ClassifierDispatchPolicy,
    ConversationPhase,
    ConversationPipeline,
    ConversationRouter,
    ConversationState,
    Discussion,
    DispatchCandidate,
    DispatchDecision,
    DispatchDecisionEvent,
    DispatchPolicy,
    DispatchTurn,
    HandoffHandler,
    HandoffRequest,
    HandoffResult,
    Loop,
    MockDispatchPolicy,
    Orchestration,
    Pipeline,
    PipelineStage,
    ResultTool,
    RoutingConditions,
    RoutingRule,
    SpeakQueue,
    SpeakQueueChange,
    SpeakQueueEvent,
    Supervisor,
    Swarm,
    get_conversation_state,
    save_conversation_state,
    set_conversation_state,
    setup_handoff,
)
from roomkit.providers.ai import ModelPricing, ResponseSchemaError
from roomkit.providers.image import (
    ImageAttempt,
    ImageCapabilities,
    ImageGenerationError,
    ImageModelInfo,
    ImageOptions,
    ImageProgressCallback,
    ImageProvider,
    ImageResult,
    MockImageProvider,
)
from roomkit.sandbox import SandboxExecutor, SandboxResult
from roomkit.skills import (
    MCPSkill,
    MCPSkillServer,
    RequiresMatch,
    ScriptExecutor,
    Skill,
    SkillEntry,
    SkillExecutionRequest,
    SkillMetadata,
    SkillRegistry,
    SkillResource,
)
from roomkit.speaking import (
    AlwaysSpeak,
    AnswerOnly,
    ClassifierSpeakPolicy,
    CutReply,
    LLMThinker,
    MockSpeakPolicy,
    MockThinker,
    SpeakDecision,
    SpeakDecisionEvent,
    SpeakPolicy,
    SpeakTurn,
    Thinker,
    Thought,
    ThoughtEvent,
)
from roomkit.store import ConversationStore, InMemoryStore
from roomkit.telemetry.redaction import content_logging_enabled, set_content_logging
from roomkit.tools.base import Tool, ToolSource
from roomkit.tools.human_input import HumanInputHandler, HumanInputToolHandler
from roomkit.tools.policy import RoleOverride, ToolPolicy
from roomkit.turns import (
    AgentPresence,
    Beat,
    Beats,
    BeatWriter,
    BrokerMessage,
    ChannelCall,
    ChannelControl,
    ChannelResult,
    CommittedEvent,
    DistributedTurnBackend,
    ExecutorInfo,
    ExecutorLink,
    InboxEntry,
    InMemoryTurnBackend,
    InMemoryTurnBroker,
    InMemoryTurnRegistry,
    OwnerEvents,
    OwnerHost,
    OwnerTool,
    OwnerTools,
    PreviousTurn,
    RegistryView,
    RoomAttached,
    RoomCall,
    RoomDetached,
    RoomOwner,
    RoomPublication,
    TurnBackend,
    TurnBroker,
    TurnClient,
    TurnExecutor,
    TurnHost,
    TurnInbox,
    TurnLink,
    TurnRegistry,
    TurnRequest,
    TurnTimeouts,
    current_turn_host,
    current_turn_id,
)
from roomkit.video.events import VideoDetectionEvent
from roomkit.video.pipeline.filter import (
    MockFaceTouchFilter,
)
from roomkit.voice.pipeline.agc.simple import SimpleAGCProvider
from roomkit.voice.realtime.injection import VoiceInjectionResult
from roomkit.voice.realtime.reasoning import (
    AgentReasoningBackend,
    AIProviderReasoningBackend,
    ReasoningBackend,
    ReasoningCutShortError,
    ReasoningOutput,
    ReasoningRequest,
    ToolCallResult,
    TranscriptLine,
)
from roomkit.voice.stt.language import STTLanguageLock
from roomkit.voice.testing import PCMAudio, ScenarioVoiceBackend, TraceEntry, VoiceTrace
from roomkit.voice.tts.context import (
    ConversationTurn,
    TTSContext,
    TTSContextConfig,
    TTSContextLevel,
)
from roomkit.voice.tts.library import CustomVoice, VoiceConsentError, VoiceLibrary
from roomkit.voice.voices import DialogueTurn, VoiceInfo

# AI documentation helpers (lazy import to avoid file I/O at import time)


def get_llms_txt() -> str:
    """Get the contents of llms.txt for LLM consumption."""
    from roomkit.ai_docs import get_llms_txt as _get_llms_txt

    return _get_llms_txt()


def get_agents_md() -> str:
    """Get the contents of AGENTS.md for AI coding assistants."""
    from roomkit.ai_docs import get_agents_md as _get_agents_md

    return _get_agents_md()


def get_llms_full_txt() -> str:
    """Get the contents of llms-full.txt (comprehensive documentation)."""
    from roomkit.ai_docs import get_llms_full_txt as _get_llms_full_txt

    return _get_llms_full_txt()


def get_ai_context() -> str:
    """Get combined AI context (AGENTS.md + llms.txt)."""
    from roomkit.ai_docs import get_ai_context as _get_ai_context

    return _get_ai_context()


if TYPE_CHECKING:
    from roomkit.classifiers import (
        GeminiClassifier,
        JevClassifier,
        LlamaCppClassifier,
        OpenAIClassifier,
        SystemOneClassifier,
    )
    from roomkit.conference import LiveKitConferenceBackend, LiveKitConfig
    from roomkit.console import DiscussionConsole, RoomKitConsole
    from roomkit.local_models import (
        LocalModel,
        ModelDownloadError,
        ModelFile,
        ModelNotDownloadedError,
    )
    from roomkit.providers.cerebras import CerebrasAIProvider, CerebrasConfig
    from roomkit.store.sqlite import SQLiteSchemaError, SQLiteStore
    from roomkit.turns.redis import RedisTurnBackend
    from roomkit.video.pipeline.filter import (
        FaceTouchConfig,
        FaceTouchFilter,
        FaceTouchSensitivity,
        FaceZone,
    )
    from roomkit.voice.pipeline.denoiser.webrtc import WebRTCNoiseSuppressorProvider
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "LocalModel": "roomkit.local_models",
            "ModelDownloadError": "roomkit.local_models",
            "ModelFile": "roomkit.local_models",
            "ModelNotDownloadedError": "roomkit.local_models",
            "RoomKitConsole": "roomkit.console",
            "DiscussionConsole": "roomkit.console",
            "LiveKitConferenceBackend": "roomkit.conference.livekit",
            "LiveKitConfig": "roomkit.conference.livekit",
            "FaceTouchConfig": "roomkit.video.pipeline.filter",
            "FaceTouchFilter": "roomkit.video.pipeline.filter",
            "FaceTouchSensitivity": "roomkit.video.pipeline.filter",
            "FaceZone": "roomkit.video.pipeline.filter",
            "WebRTCNoiseSuppressorProvider": "roomkit.voice.pipeline.denoiser.webrtc",
            "GeminiClassifier": "roomkit.classifiers",
            "JevClassifier": "roomkit.classifiers",
            "LlamaCppClassifier": "roomkit.classifiers",
            "OpenAIClassifier": "roomkit.classifiers",
            "SQLiteSchemaError": "roomkit.store.sqlite",
            "RedisTurnBackend": "roomkit.turns.redis",
            "SQLiteStore": "roomkit.store.sqlite",
            "SystemOneClassifier": "roomkit.classifiers",
            "CerebrasAIProvider": "roomkit.providers.cerebras",
            "CerebrasConfig": "roomkit.providers.cerebras",
        },
    )


__all__ = [
    "VoiceDeliveryRecord",
    "VoiceInjectionResult",
    "CerebrasAIProvider",
    "CerebrasConfig",
    "__version__",
    # Framework
    "RoomKit",
    # Errors
    "RoomKitError",
    "KitClosedError",
    "ShutdownCancelledError",
    "RoomClosedError",
    "TransitionRefusedError",
    "ProcessTimeoutError",
    "ReentrantCallError",
    "ReentryLoopCapError",
    "RoomNotFoundError",
    "EventNotFoundError",
    "TaskNotFoundError",
    "IdempotencyKeyTakenError",
    "EventIndexTakenError",
    "RoomAlreadyExistsError",
    "ChangeRefusedError",
    "ChannelNotFoundError",
    "ChannelAlreadyRegisteredError",
    "ChannelNotRegisteredError",
    "ParticipantNotFoundError",
    "ParticipantExistsError",
    "ParticipantNotAdmittedError",
    "ProviderDeliveryError",
    "NoRecipientError",
    "VerificationRefusedError",
    "Verification",
    "VerificationPolicy",
    "VerificationRequest",
    "VerificationRequestStatus",
    "VerificationStatus",
    "IdentityNotFoundError",
    "AddressLinkedError",
    "SourceAlreadyAttachedError",
    "SourceNotFoundError",
    "VoiceBackendNotConfiguredError",
    "VoiceNotConfiguredError",
    "VoiceSessionEndedError",
    "ConferenceAlreadyAttachedError",
    "ConferenceCapabilityError",
    "ConferenceCloseError",
    "HumanInputRejectedError",
    "RoomNotAttachedError",
    "ToolFailedError",
    "ToolRefusedError",
    "TaskCutShortError",
    "TaskTurnFailedError",
    "TurnCutShortError",
    "TurnLinkError",
    "RemoteTurnError",
    "ToolTimeoutError",
    "ChannelRefusalError",
    "UnservedToolCallError",
    "ToolNameCollisionError",
    # Delivery
    "DeliveryBackend",
    "DeliveryItem",
    "DeliveryItemStatus",
    "DeliveryContext",
    "DeliveryStrategy",
    "Immediate",
    "InMemoryDeliveryBackend",
    "Queued",
    "WaitForIdle",
    # Hooks (kit.hook_engine, add_room_hook())
    "HookEngine",
    "HookRegistration",
    # Turn execution (RFC §10.6)
    "TURN_TRIGGERS",
    "Beat",
    "BeatWriter",
    "Beats",
    "BrokerMessage",
    "ChannelCall",
    "CommittedEvent",
    "ChannelControl",
    "ChannelResult",
    "DistributedTurnBackend",
    "ExecutorInfo",
    "ExecutorLink",
    "InMemoryTurnBackend",
    "InMemoryTurnBroker",
    "InMemoryTurnRegistry",
    "InboxEntry",
    "OwnerEvents",
    "OwnerHost",
    "OwnerTool",
    "OwnerTools",
    "PreviousTurn",
    "RedisTurnBackend",
    "RegistryView",
    "RoomAttached",
    "RoomCall",
    "RoomOwner",
    "RoomPublication",
    "RoomDetached",
    "TurnBackend",
    "TurnBroker",
    "TurnClient",
    "TurnExecutor",
    "TurnHost",
    "TurnInbox",
    "TurnLink",
    "TurnRegistry",
    "TurnRequest",
    "TurnTimeouts",
    "current_turn_host",
    "current_turn_id",
    # Channels
    "ACPChannel",
    "ACPContextContributor",
    "MCPServersForRoom",
    "acp_event_text",
    "ACPTransport",
    "ACPSessionInvalidatedError",
    "Agent",
    "AgentIdentity",
    "AgentPresence",
    "AIChannel",
    "ModelObservation",
    "ObservationPolicy",
    "ObservationRequest",
    "AIChannelTurnConfig",
    "AIRouter",
    "FallbackRouter",
    "RouteReason",
    "RouteRequest",
    "AudioVideoChannel",
    "BuzzChannel",
    "Channel",
    "CLIChannel",
    "HostChannel",
    "DeclaredChannel",
    "ConferenceChannel",
    "DiscordChannel",
    "EmailChannel",
    "FrameworkAwareChannel",
    "RealtimeModelHost",
    "hosts_realtime_model",
    "HTTPChannel",
    "IMessageChannel",
    "MessengerChannel",
    "RCSChannel",
    "RequiresMatch",
    "ResponseMetadata",
    "RealtimeAudioVideoChannel",
    "RealtimeVoiceChannel",
    # Turn notes (RFC §6.4)
    "TURN_NOTES_HEADER",
    "add_turn_note",
    "split_turn_notes",
    # Tool Search
    "TOOL_FIND_TOOLS",
    "TOOL_LIST_TOOLS",
    "TOOL_SEARCH_INFRA_TOOL_NAMES",
    # Reasoning delegation (RFC §12.4.1)
    "AgentReasoningBackend",
    "AIProviderReasoningBackend",
    "ReasoningBackend",
    "ReasoningCutShortError",
    "ReasoningOutput",
    "ReasoningRequest",
    "ToolCallResult",
    "TranscriptLine",
    "SMSChannel",
    "StdioACPTransport",
    "TeamsChannel",
    "TelegramChannel",
    "TransportChannel",
    "Addressing",
    "ChannelAddressing",
    "addressing_of",
    "VideoChannel",
    "VoiceChannel",
    "SimpleAGCProvider",
    "WebRTCNoiseSuppressorProvider",
    "STTLanguageLock",
    "ConversationTurn",
    "TTSContext",
    "TTSContextConfig",
    "TTSContextLevel",
    "DialogueTurn",
    "VoiceInfo",
    "CustomVoice",
    "VoiceConsentError",
    "VoiceLibrary",
    "PCMAudio",
    "ScenarioVoiceBackend",
    "TraceEntry",
    "VoiceTrace",
    "WebSocketChannel",
    "WhatsAppChannel",
    "WhatsAppPersonalChannel",
    # Enums (core)
    "Access",
    "AgentResponsePolicy",
    "ChannelCategory",
    "ChannelType",
    "EventDirection",
    "EventStatus",
    "EventType",
    "HookExecution",
    "HookTrigger",
    "RoomStatus",
    "Visibility",
    # Orchestration
    "ConversationPhase",
    "ConversationPipeline",
    "ConversationRouter",
    "ConversationState",
    "get_conversation_state",
    "received_events",
    "visibility_allows",
    "visible_events",
    "save_conversation_state",
    "set_conversation_state",
    "HANDOFF_TOOL",
    "SUBMIT_RESULT",
    "ResultTool",
    "HandoffHandler",
    "HandoffRequest",
    "HandoffResult",
    "setup_handoff",
    "Discussion",
    "ClassifierDispatchPolicy",
    "DispatchCandidate",
    "DispatchDecision",
    "DispatchDecisionEvent",
    "DispatchPolicy",
    "DispatchTurn",
    "MockDispatchPolicy",
    "Loop",
    "Orchestration",
    "Pipeline",
    "PipelineStage",
    "RoutingConditions",
    "RoutingRule",
    "SpeakQueue",
    "SpeakQueueChange",
    "SpeakQueueEvent",
    "Supervisor",
    "Swarm",
    # Conference (SFU orchestration — RFC §12.10)
    "CONFERENCE_ADDRESS_KEYS",
    "CONFERENCE_METADATA_KEY",
    "CONFERENCE_UNASSERTED_METADATA_KEY",
    "BotSession",
    "ConferenceAccess",
    "ConferenceBackend",
    "ConferenceBargeIn",
    "ConferenceCapability",
    "ConferenceGrants",
    "ConferenceInterruptionConfig",
    "ConferenceInterruptionScope",
    "ConferenceParticipant",
    "ConferenceRealtimeConfig",
    "ConferenceRecordingConfig",
    "ConferenceRecordingStarted",
    "ConferenceRecordingStopped",
    "ConferenceToolHandler",
    "ConferenceTrack",
    "ConferenceTranscription",
    "UtteranceTiming",
    "LiveKitConferenceBackend",
    "LiveKitConfig",
    "MockConferenceBackend",
    "MockDelivery",
    "MockFaults",
    "MockTrackFormat",
    "MockUtterance",
    "TrackKind",
    # Observability / privacy
    "content_logging_enabled",
    "set_content_logging",
    # Storage
    "ConversationStore",
    "EventFilter",
    "InMemoryStore",
    "RoomFilter",
    "SQLiteSchemaError",
    "SQLiteStore",
    "PersistencePolicy",
    # Locking (extension point — RFC §13.5)
    "InMemoryLockManager",
    "RoomLockManager",
    "track_host_room_lock",
    # Inbound routing (extension point)
    "DefaultInboundRoomRouter",
    "InboundRoomRouter",
    # Memory
    "MemoryProvider",
    "MemoryResult",
    "TurnFootprint",
    # Sandbox
    "SandboxExecutor",
    "SandboxResult",
    # Skills
    "MCPSkill",
    "MCPSkillServer",
    "ScriptExecutor",
    "Skill",
    "SkillEntry",
    "SkillExecutionRequest",
    "SkillMetadata",
    "SkillRegistry",
    "SkillResource",
    "Answers",
    "ChoiceAnswer",
    "ChoiceQuestion",
    "Classifier",
    "ClassifierError",
    "GeminiClassifier",
    "JevClassifier",
    "LLMClassifier",
    "LlamaCppClassifier",
    "MockClassifier",
    "OpenAIClassifier",
    "ScoreAnswer",
    "ScoreQuestion",
    "SystemOneClassifier",
    "YesNoAnswer",
    "YesNoQuestion",
    "AlwaysSpeak",
    "AnswerOnly",
    "ClassifierSpeakPolicy",
    "CutReply",
    "MockSpeakPolicy",
    "SpeakDecision",
    "SpeakDecisionEvent",
    "SpeakPolicy",
    "SpeakTurn",
    "LLMThinker",
    "MockThinker",
    "Thinker",
    "Thought",
    "ThoughtEvent",
    # Tools
    "HumanInputHandler",
    "HumanInputToolHandler",
    "RoleOverride",
    "ToolPolicy",
    "ToolSource",
    # Human-in-the-loop models
    "PendingInput",
    "PendingInputEvent",
    "PendingInputStatus",
    # Models (core)
    "AIGenerationEvent",
    "AIResponseEvent",
    "AfterResponseCallback",
    "BeforeGenerationCallback",
    "ChannelBinding",
    "ChannelCapabilities",
    "ChannelDeclaration",
    "ChannelOutput",
    "DeclaredTool",
    "DeliveryError",
    "DeliveryHandle",
    "SUPERSEDED",
    "DeliveryOutcome",
    "DeliveryResult",
    "DeliveryStatus",
    "EventSource",
    "FrameworkEvent",
    "HookResult",
    "ImageProvider",
    "ImageAttempt",
    "ImageCapabilities",
    "ImageGenerationError",
    "ImageModelInfo",
    "ImageOptions",
    "ImageProgressCallback",
    "ImageResult",
    "InjectedEvent",
    "EventReport",
    "InboundMessage",
    "InboundResult",
    "MockImageProvider",
    "ModelPricing",
    "ResponseSchemaError",
    "Participant",
    "PlanUpdatedEvent",
    "ProviderResult",
    "RESPONSE_SEGMENT_SEPARATOR",
    "Room",
    "RoomContext",
    "RoomEvent",
    "RoomTimers",
    "SessionStartedEvent",
    "refuse_too_deep",
    "response_transcript",
    "TextContent",
    "ThinkingEvent",
    "ThreadSummary",
    "Tool",
    "ToolCallCallback",
    "ToolCallObserver",
    "ToolCallContent",
    "ToolCallOutcome",
    "ToolCallEvent",
    "ToolCallVerdict",
    "ToolRoundEvent",
    "ContinuationPolicy",
    "EmptyEventDescriber",
    "AttachedMedia",
    "MediaResolver",
    "RunSkillScriptTool",
    "ToolHandler",
    "VideoDetectionEvent",
    # Video pipeline filters
    "FaceTouchConfig",
    "FaceTouchFilter",
    "FaceTouchSensitivity",
    "FaceZone",
    "MockFaceTouchFilter",
    "get_current_voice_session",
    # Local model files
    "LocalModel",
    "ModelDownloadError",
    "ModelFile",
    "ModelNotDownloadedError",
    # Console (optional)
    "RoomKitConsole",
    "DiscussionConsole",
    # AI docs
    "get_agents_md",
    "get_ai_context",
    "get_llms_full_txt",
    "get_llms_txt",
]

_deprecate_provider_exports(
    globals(),
    {
        "LocalModel": "roomkit_providers.local_models.LocalModel",
        "ModelDownloadError": "roomkit_providers.local_models.ModelDownloadError",
        "ModelFile": "roomkit_providers.local_models.ModelFile",
        "ModelNotDownloadedError": "roomkit_providers.local_models.ModelNotDownloadedError",
        "RoomKitConsole": "roomkit_providers.console.RoomKitConsole",
        "LiveKitConferenceBackend": "roomkit_providers.conference.LiveKitConferenceBackend",
        "LiveKitConfig": "roomkit_providers.conference.LiveKitConfig",
        "FaceTouchConfig": "roomkit_providers.video.FaceTouchConfig",
        "FaceTouchFilter": "roomkit_providers.video.FaceTouchFilter",
        "FaceTouchSensitivity": "roomkit_providers.video.FaceTouchSensitivity",
        "FaceZone": "roomkit_providers.video.FaceZone",
        "WebRTCNoiseSuppressorProvider": (
            "roomkit_providers.pipeline.denoiser.WebRTCNoiseSuppressorProvider"
        ),
        "CerebrasAIProvider": "roomkit_providers.llm.cerebras.Cerebras",
        "CerebrasConfig": "roomkit_providers.llm.cerebras.CerebrasConfig",
        "GeminiClassifier": "roomkit_providers.classifiers.gemini.GeminiClassifier",
        "JevClassifier": "roomkit_providers.classifiers.jev.JevClassifier",
        "LlamaCppClassifier": "roomkit_providers.classifiers.llamacpp.LlamaCppClassifier",
        "OpenAIClassifier": "roomkit_providers.classifiers.openai.OpenAIClassifier",
        "RedisTurnBackend": "roomkit_providers.turns.RedisTurnBackend",
        "SQLiteSchemaError": "roomkit_providers.store.SQLiteSchemaError",
        "SQLiteStore": "roomkit_providers.store.SQLiteStore",
        "SystemOneClassifier": "roomkit_providers.classifiers.system_one.SystemOneClassifier",
    },
)
