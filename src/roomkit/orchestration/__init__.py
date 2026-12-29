"""Multi-agent conversation orchestration for RoomKit.

Provides ConversationState, ConversationRouter, HandoffHandler,
ConversationPipeline, orchestration strategies, and supporting models
for multi-agent routing, handoff, and pipeline workflows.
"""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.orchestration.base import Orchestration
from roomkit.orchestration.handoff import (
    HANDOFF_TOOL,
    HandoffHandler,
    HandoffMemoryProvider,
    HandoffRequest,
    HandoffResult,
    build_handoff_tool,
    setup_handoff,
)
from roomkit.orchestration.pipeline import (
    ConversationPipeline,
    PipelineStage,
)
from roomkit.orchestration.result import SUBMIT_RESULT, MissingResult, ResultTool
from roomkit.orchestration.router import (
    ConversationRouter,
    RoutingConditions,
    RoutingRule,
)
from roomkit.orchestration.session_audit import (
    JSONLSessionAuditor,
    SessionAuditEntry,
    SessionAuditor,
)
from roomkit.orchestration.state import (
    ConversationPhase,
    ConversationState,
    PhaseTransition,
    get_conversation_state,
    save_conversation_state,
    set_conversation_state,
)
from roomkit.orchestration.status_bus import (
    InMemoryStatusBackend,
    StatusBackend,
    StatusBus,
    StatusCallback,
    StatusEntry,
    StatusLevel,
)
from roomkit.orchestration.strategies import (
    ClassifierDispatchPolicy,
    Discussion,
    DispatchCandidate,
    DispatchDecision,
    DispatchDecisionEvent,
    DispatchPolicy,
    DispatchTurn,
    Loop,
    MockDispatchPolicy,
    Pipeline,
    SpeakQueue,
    SpeakQueueChange,
    SpeakQueueEvent,
    Supervisor,
    Swarm,
)
from roomkit.orchestration.tool_audit import (
    ConsoleToolAuditor,
    JSONLToolAuditor,
    ToolAuditEntry,
    ToolAuditor,
    audit_tool_handler,
)

__all__ = [
    # ABC
    "Orchestration",
    # Strategies
    "Discussion",
    "Loop",
    "Pipeline",
    "Supervisor",
    "Swarm",
    # Discussion's speak queue (RFC §19.7.5)
    "SpeakQueue",
    "SpeakQueueChange",
    "SpeakQueueEvent",
    # Discussion's dispatch policy (RFC §19.7.5 rule 18)
    "ClassifierDispatchPolicy",
    "DispatchCandidate",
    "DispatchDecision",
    "DispatchDecisionEvent",
    "DispatchPolicy",
    "DispatchTurn",
    "MockDispatchPolicy",
    # State
    "ConversationPhase",
    "ConversationState",
    "PhaseTransition",
    "get_conversation_state",
    "save_conversation_state",
    "set_conversation_state",
    # Router
    "ConversationRouter",
    "RoutingConditions",
    "RoutingRule",
    # Handoff
    "HANDOFF_TOOL",
    "HandoffHandler",
    "HandoffMemoryProvider",
    "HandoffRequest",
    "HandoffResult",
    "build_handoff_tool",
    "setup_handoff",
    # Pipeline
    "ConversationPipeline",
    "PipelineStage",
    # Status Bus
    "InMemoryStatusBackend",
    "StatusBackend",
    "StatusBus",
    "StatusCallback",
    "StatusEntry",
    "StatusLevel",
    # Session Audit
    "JSONLSessionAuditor",
    "SessionAuditEntry",
    "SessionAuditor",
    # Tool Audit
    "ConsoleToolAuditor",
    "JSONLToolAuditor",
    "ToolAuditEntry",
    "ToolAuditor",
    "audit_tool_handler",
    # Structured results of a delegation
    "MissingResult",
    "ResultTool",
    "SUBMIT_RESULT",
]

if TYPE_CHECKING:
    from roomkit.orchestration.status_redis import RedisStatusBackend
else:
    __getattr__ = lazy_exports(
        __name__, {"RedisStatusBackend": "roomkit.orchestration.status_redis"}
    )

__all__ += ["RedisStatusBackend"]

_deprecate_provider_exports(
    globals(),
    {
        "RedisStatusBackend": "roomkit_providers.orchestration.RedisStatusBackend",
    },
)
