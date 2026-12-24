"""The members a scenario may hold, so a runner never ignores one it does not know.

roomkit-specs ``conformance/scenario.schema.json`` is the scenario's grammar;
this is its skeleton, checked before a run: a member the runner would not read
(a misspelled expectation, a step of no known kind) fails the scenario rather
than pass unread. Records in the RFC's serialized form (messages, contents,
templates, capabilities) are the implementation's to read, and open here.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from roomkit.providers.ai import FinishReason
from tests.conformance._acp import AFTER_REPLY as ACP_AFTER_REPLY
from tests.conformance._acp import AGENT as ACP_AGENT
from tests.conformance._acp import INITIALIZE as ACP_INITIALIZE
from tests.conformance._acp import PROMPT as ACP_PROMPT
from tests.conformance._acp import REFUSAL as ACP_REFUSAL
from tests.conformance._acp import SESSION_REPLY as ACP_SESSION_REPLY
from tests.conformance._acp_context import context_problems
from tests.conformance._acp_handler import handler_problems
from tests.conformance._acp_mcp import mcp_problems
from tests.conformance._acp_permissions import permission_problems
from tests.conformance._addressing import ADDRESSING_ARGUMENTS
from tests.conformance._audio_focus import FOCUS_ARGUMENTS
from tests.conformance._audits import AUDIT_ARGUMENTS
from tests.conformance._av import AV_ARGUMENTS
from tests.conformance._below_kit import BELOW_KIT_ARGUMENTS
from tests.conformance._capture import CAPTURE_ARGUMENTS, CAPTURE_SOURCE
from tests.conformance._capture import CHANNEL_MEMBERS as CAPTURE_MEMBERS
from tests.conformance._clock import CLOCK_ARGUMENTS
from tests.conformance._conference import CONFERENCE_ARGUMENTS
from tests.conformance._continuation import channel_problems as continuation_problems
from tests.conformance._delegate_tool import DELEGATE_TOOL_ARGUMENTS
from tests.conformance._delivery import DELIVERY_ARGUMENTS
from tests.conformance._delivery_strategy import CALL_MEMBERS, STRATEGY_MEMBERS
from tests.conformance._discussion import (
    CLASSIFIER_DISPATCH_MEMBERS,
    DISCUSSION_ARGUMENTS,
    DISCUSSION_MEMBERS,
    DISPATCH_MEMBERS,
    classifier_dispatch_problems,
)
from tests.conformance._executors import EXECUTOR_ARGUMENTS
from tests.conformance._handler_scripts import DELEGATE_MEMBERS as SCRIPT_DELEGATE
from tests.conformance._handoff import HANDOFF_ARGUMENTS
from tests.conformance._host_verbs import (
    HOST_ARGUMENTS,
    HOST_CALL,
    HOST_CALLS_SCRIPT,
    HOST_HANDLER,
)
from tests.conformance._inputs import INPUT_ARGUMENTS
from tests.conformance._kit_executor import KIT_EXECUTOR_ARGUMENTS
from tests.conformance._mcp_shape import MCP_HOST_ARGUMENTS
from tests.conformance._mcp_shape import mcp_problems as host_mcp_problems
from tests.conformance._media import ATTACHED_MEDIA, MEDIA_RESOLVER
from tests.conformance._members import MEMBER_ARGUMENTS
from tests.conformance._platform import platform_problems
from tests.conformance._realtime_io import (
    INJECT_ANSWER_MEMBERS,
    INJECT_RESULT_MEMBERS,
    PIPELINE_MEMBERS,
    SESSION_MEMBERS,
)
from tests.conformance._realtime_reads import CHANNEL_MEMBERS as READS_MEMBERS
from tests.conformance._realtime_reads import ON_USAGE_MEMBERS
from tests.conformance._realtime_session import REALTIME_ARGUMENTS, STATE_MEMBERS
from tests.conformance._realtime_tools import (
    BACKEND_ACTION,
    REALTIME,
    REALTIME_TOOL,
    REASONING,
)
from tests.conformance._realtime_tools import DELEGATE as REALTIME_DELEGATE
from tests.conformance._recording import RECORDING_ARGUMENTS
from tests.conformance._routing import (
    CONDITIONS,
    CUSTOM,
    ROUTER,
    ROUTING_ARGUMENTS,
    ROUTING_RULE,
    TRANSITION,
)
from tests.conformance._skill_registry_shape import SKILL_REGISTRY_ARGUMENTS, registry_problems
from tests.conformance._sources import SCRIPTED_SOURCE, SOURCE_ARGUMENTS, SOURCE_START_REACTION
from tests.conformance._speaking import channel_problems as speaking_problems
from tests.conformance._speaking import hook_problems as speaking_hook_problems
from tests.conformance._store import READ_MARKER_ARGUMENTS, STORE_ARGUMENTS
from tests.conformance._strategies import (
    LOOP,
    PIPELINE,
    STRATEGY,
    STRATEGY_ARGUMENTS,
    STRATEGY_STEP,
    STRATEGY_UNINSTALL,
    SUPERVISOR,
    SWARM,
)
from tests.conformance._task_runner import ON_COMPLETE, TASK_RUNNER
from tests.conformance._tasks import TASK_ARGUMENTS
from tests.conformance._thinking import channel_problems as thinking_problems
from tests.conformance._tool_context import TOOL_CONTEXT_ARGUMENTS
from tests.conformance._traces import TRACE_ARGUMENTS
from tests.conformance._verification import VERIFICATION_ARGUMENTS
from tests.conformance._video import VIDEO_ARGUMENTS
from tests.conformance._voice import VOICE_ARGUMENTS
from tests.conformance._websocket import (
    WEBSOCKET_ARGUMENTS,
    connection_problems,
    websocket_problems,
)

# `rules` and `requirements` cite the RFC for the checker; the runner ignores them.
TOP = {
    "$schema",
    "id",
    "title",
    "rules",
    "requirements",
    "requires_features",
    "reentrancy",
    "notes",
    "setup",
    "steps",
    "expect",
}
SETUP = {
    "kit",
    "channels",
    "rooms",
    "hooks",
    "identity_hooks",
    "identities",
    "strategies",
    "session_auditor",
    "audit_files",
    "processes",
    "executors",
    "event_handlers",
    "sources",
    "capture_sources",
    "virtual_clock",
}
PROCESS = {"id", "verification_policy", "store", "close_grace_ms"}
EVENT_HANDLER = {"event", "reactions"}
EVENT_HANDLER_REACTION = {"when", "repeat", "registers", "spawn", "gate", "do"}
EXECUTOR = {
    "error_classes",
    "telemetry",
    "scoring",
    "attached_media",
    "media_resolver",
    "host_predicate",
    "kit",
    "id",
    "hosts",
    "builds",
    "organizations",
    "max_channels",
    "hooks",
    "room_hooks",
    "started",
    "answers",
    "gate",
    "own_process",
}
TURN_TIMEOUTS = {"accept_ms", "heartbeat_interval_ms", "heartbeat_timeout_ms", "cancel_ms"}
VERB = {"raises_class", "result", "keeps", "reads", "forgets", "gate", "fail", "do"}
KIT = {
    "error_classes",
    "telemetry",
    "scoring",
    "max_chain_depth",
    "process_timeout_ms",
    "close_grace_ms",
    "router",
    "identity_resolver",
    "identity_channel_types",
    "identity_timeout_ms",
    "delivery_backend",
    "delivery_strategy",
    "verification_policy",
    "media_resolver",
    "attached_media",
    "orchestration",
    "delivery_gap_timeout_ms",
    "lock_manager",
    "realtime",
    "inbound_rate_limit",
    "persistence_policy",
    "turn_timeouts",
    "store_faults",
    "store_spans",
    "injects_context",
    "store_owner",
    "store_voice_reservations",
    "task_runner",
    "shared_realtime",
    "turn_backend_faults",
    "executor_catalogue",
    "turn_backend_contract_only",
}
LOCK_MANAGER = {"kind", "release_error"}
REALTIME_BACKEND = {"max_queue_size", "publish_gate"}
RATE_LIMIT = {"max_per_second", "max_per_minute", "max_per_hour"}
PERSISTENCE_POLICY = {"persist_types", "exclude_types"}
DELIVERY_BACKEND = {
    "retry_delay_ms",
    "max_retry_delay_ms",
    "max_queue_size",
    "max_dead_letter_size",
    "redelivers_acknowledged",
}
RESOLVER = {"answers"}
RESOLVER_ANSWER = {"when", "repeat", "gate", "fail", "result"}
RESOLVER_WHEN = {"sender_id", "channel_id", "room_id", "text"}
IDENTITY_HOOK = {"name", "trigger", "channel_types", "channel_ids", "directions", "reactions"}
IDENTITY_REACTION = {"when", "repeat", "gate", "fail", "result"}
CHANNEL = {
    "id",
    "type",
    "category",
    "direction",
    "capabilities",
    "recipient_key",
    "realtime",
    "parse",
    "on_event",
    "deliver",
    "streams",
    "default_deliver_stream",
    "deliver_cut",
    "steers_room_turns",
    "serializes_room_turns",
    "reads_usage",
    "reads_loop_end",
    "deliver_stream",
    "on_room_attached",
    "on_room_detached",
    "close",
    "update_binding",
    "model",
    "acp",
    "mcp_servers",
    "server_instructions",
    "tools",
    "tool_handler",
    "tool_policy",
    "max_tool_rounds",
    "max_empty_retries",
    "continuation",
    "speak_policy",
    "speak_timeout_ms",
    "thinker",
    "think_wait_ms",
    "external_tool_handler",
    "max_context_events",
    "tool_loop_timeout_ms",
    "tool_timeout_ms",
    "tool_timeouts_ms",
    "tool_concurrency",
    "early_tools",
    "failing_callbacks",
    "tool_barriers",
    "tool_repeat_policy",
    "tool_invalidation",
    "observations",
    "turn_budget_tokens",
    "reasoning_effort",
    "response_schema",
    "turn_budget_usd",
    "system_prompt",
    "temperature",
    "max_tokens",
    "config_provider",
    "skills",
    "skills_requires_match",
    "skills_in_prompt",
    "capability_prompt",
    "script_executor",
    "sandbox",
    "thinking_budget",
    "enable_thinking",
    "enable_planning",
    "thinking_coalesce_ms",
    "thinking_coalesce_chars",
    "publish_thinking_text",
    "publish_tool_call_text",
    "text_coalesce_ms",
    "text_coalesce_chars",
    "publish_text_deltas",
    "tool_call_intents",
    "tool_call_intents_required",
    "tool_call_intents_only",
    "retry_policy",
    "fallback_model",
    "router",
    "serving",
    "max_author_images",
    "evict_threshold_tokens",
    "describe_empty_event",
    "serialize_room_turns",
    "steer_room_turns",
    "human_input",
    "kit_tools",
    "audit",
    "tool_search",
    "tool_search_pinned",
    "tool_search_threshold",
    "tool_search_threshold_pct",
    "tool_search_miss_hint",
    "tool_search_threshold_tokens",
    "addresses",
    "addressing",
    "platform",
    "websocket",
    "streams_in",
    "recent_events_window",
    "sender_is_participant",
    "memory",
    "agent",
    "declared",
    "takes_owner_tools",
    "holds_end",
    "verbs",
}
ADDRESSES = {"normalizes", "conversation_key", "recipient_at"}
ADDRESSING = {"country_code"}
AGENT = {
    "name",
    "role",
    "description",
    "purpose",
    "scope",
    "language",
    "identity_in_prompt",
    "greeting",
    "auto_greet",
    "voice",
}
MODEL = {
    "rounds",
    "streaming",
    "vision",
    "pricing",
    "context_window",
    "max_tools",
    "name",
    "provider",
    "chat_dialect",
    "deferred_tools",
    "response_schema",
    "response_schema_with_tools",
    "fails_once_closed",
    "stream_text_only",
    "refuses_images",
}
_FINISH_REASONS = frozenset(reason.value for reason in FinishReason)
"""The words a scripted round may end on: the provider contract's (RFC §6.7)."""

MODEL_ROUND = {
    "text",
    "deltas",
    "thinking",
    "calls",
    "finish_reason",
    "usage",
    "usage_at_start",
    "fails",
    "done",
    "gate",
    "refuses",
    "before_done_gate",
    "failure_after_calls",
    "failure_after_done",
    "stream",
    "whole_response",
}
REFUSES = {"status", "message", "context_overflow", "provider", "retryable"}
AI_ROUTER = {"models", "turns", "retries", "name"}
RETRY_POLICY = {"max_retries", "base_delay_ms", "max_delay_ms", "exponential_base"}
MODEL_CALL = {"id", "name", "arguments", "cut", "metadata", "served"}
TOOL = {
    "name",
    "description",
    "parameters",
    "tags",
    "changes_state",
    "wait_for_steering",
    "returns",
    "raises",
    "raises_native",
    "fails",
    "refuses",
    "hangs",
    "declines",
    "gate",
    "declared",
    "returns_json",
    "returns_allowed_names",
    "returns_actor",
    "returns_requester",
    "returns_report",
    "posts_progress",
    "report_claim_probe",
    "host_calls",
    "writes_record",
    "writes_structured_content",
    "returns_parts",
}
RAISES = {"kind", "message"}
# A deliver reaction's ``raises``: also the ``retryable`` it declares (README,
# Reactions).
REACTION_RAISES = {*RAISES, "retryable"}
NATIVE_KINDS = {"TimeoutError"}
STRATEGY_KINDS = {"wait_for_idle", "queued", "scripted"}
MCP_SERVER = {
    "label",
    "gate_discovery",
    "declare",
    "tools",
    "server_name",
    "instructions",
    "propagate_trace_context",
    "protocol",
    "ttl_ms",
    "list_changed",
    "process",
}
MCP_TOOL = {
    "name",
    "description",
    "input_schema",
    "returns",
    "is_error",
    "output_schema",
    "content",
    "structured_content",
    "changes_tools",
}
HUMAN_INPUT = {"tool_names", "timeout_ms", "tools"}
# The members of a conference's tool script (README, "Scripted conference options").
CONFERENCE_TOOL = {"gate", "result", "fails", "declines", "delegate"}
TURN_CONFIG = {
    "tool_timeouts_ms",
    "system_prompt",
    "thinking_budget",
    "enable_thinking",
    "tools",
    "temperature",
    "max_tokens",
    "reasoning_effort",
    "response_schema",
    "turn_budget_tokens",
    "turn_budget_usd",
    "tool_handler",
    "skills",
    "skills_requires_match",
}
TURN_TOOL = {"name", "description", "parameters"}
SKILL = {
    "in_memory",
    "name",
    "description",
    "instructions",
    "references",
    "scripts",
    "allowed_tools",
    "requires",
    "unavailable",
    "unlisted",
}
HUMAN_TOOL = {"name", "description", "parameters"}
POLICY = {"allow", "deny", "role_overrides"}
ROLE_OVERRIDE = {"allow", "deny", "mode"}
MEMORY = {
    "max_events",
    "returns_current_event",
    "messages",
    "notes",
    "speakers",
    "compacts",
    "budget_aware",
    "writes_record",
    "compacting",
    "summarizing",
    "summarizer",
    "retrieval",
    "handoff",
    "records_footprint",
    "ingest_gate",
}
MEMORY_MESSAGE = {"role", "text", "parts"}
MEMORY_COMPACTION = {"messages", "keep", "fails"}
BUDGET_AWARE = {"max_context_tokens", "safety_margin_ratio", "min_events", "reserved_tokens"}
COMPACTING = {
    "max_context_tokens",
    "summary_ratio",
    "safety_margin_ratio",
    "min_events",
    "summary_cache_ttl_ms",
}
RETRIEVAL = {"sources", "max_results", "min_query_length"}
SOURCE = {"name", "results", "fails", "indexes"}
SOURCE_RESULT = {"content", "score", "source"}
SUMMARIZING = {
    "max_context_tokens",
    "tier1_ratio",
    "tier2_ratio",
    "truncate_chars",
    "summary_max_tokens",
    "min_events",
    "summary_cache_ttl_ms",
}
ROOM = {
    "id",
    "organization_id",
    "metadata",
    "store_metadata",
    "timers",
    "bindings",
    "participants",
    "status",
}
BINDING = {
    "channel_id",
    "category",
    "access",
    "muted",
    "output_muted",
    "visibility",
    "metadata",
    "participant_id",
}
HOOK = {
    "name",
    # In place of a name: a hook registered with none, recorded under this label.
    "as",
    "trigger",
    "execution",
    "priority",
    "timeout_ms",
    "channel_types",
    "channel_ids",
    "directions",
    "fail_closed",
    "needs_lock",
    "reactions",
    "router",
}
# A hook added for one room declares no filter and no timeout.
ROOM_HOOK = HOOK - {"timeout_ms", "channel_types", "channel_ids", "directions"}
REACTION = {
    "when",
    "repeat",
    "gate",
    "after_do_gate",
    "delay_ms",
    "holds_cpu_ms",
    "do",
    "fail",
    "respond",
    "output",
    "result",
    "invalid_result",
    "stop_after",
    "stop_after_rows",
    "close_while_reading",
    "hold_after",
    "hold_gate",
    "writes_record",
    "parsed",
    "unchecked",
    "refuse",
    "raises",
    "after_turn",
    "on_cut",
    "spawn",
}
# The records a channel's reaction builds, which its ``unchecked`` may name
# (README, Reactions): the event its parse builds, the responses it answers.
UNCHECKED_RECORDS = {
    "parse": frozenset({"event"}),
    "on_event": frozenset({"respond"}),
    "deliver": frozenset({"respond"}),
}
# A task the call starts and does not wait for (README, Reactions).
SPAWN = {"gate", "delay_ms", "do", "after_do_gate"}
INVALID_RESULT = {"kind", "tasks", "observations", "injected_events"}
REFUSE = {"error", "code", "retryable", "provider_message_id"}
# The built-in errors a reaction's ``raises`` names (README, Reactions).
RAISED_KINDS = {"TimeoutError"}
WHEN = {"room_id", "text", "type", "source_channel_id", "chain_depth"}
OUTPUT = {
    "tasks",
    "observations",
    "metadata_updates",
    "response_metadata",
    "error",
    "provider_result",
    "responded",
}
PROVIDER_RESULT = {"success", "provider_message_id", "error", "metadata"}
RESULT = {"action", "event", "reason", "injected_events", "tasks", "observations", "metadata"}
INJECTED = {"event", "target_channel_ids"}
OUTCOME = {"result", "error"}
ERROR = {"name", "reason"}
EXPECT = {
    "timeline",
    "rooms",
    "bindings",
    "framework_events",
    "ai_events",
    "voice_events",
    "media_events",
    "hooks",
    "hook_order",
    "channel_closes",
    "sources",
    "source_emits",
    "deliveries",
    "provider_sends",
    "websocket_sends",
    "contexts",
    "turns",
    "ingested",
    "compacted",
    "dispatch_turns",
    "observations",
    "tasks",
    "actions",
    "lifecycle",
    "models",
    "ai_routes",
    "acp_wire",
    "processes",
    "mcp_calls",
    "mcp_listings",
    "acp_permissions",
    "acp_handlers",
    "acp_mcp_requests",
    "acp_context_requests",
    "acp_prompts",
    "thinking_events",
    "tool_events",
    "custom_events",
    "presence_events",
    "subscribers",
    "status_subscribers",
    "custom_conditions",
    "footprints",
    "text_events",
    "streamed",
    "room_callbacks",
    "participants",
    "resolver",
    "router_calls",
    "media_resolver",
    "tool_audit",
    "session_audit",
    "own_audit",
    "trace_callbacks",
    "completions",
    "executors",
    "turn_ends",
    "killed_owner_frames",
    "reserved_turns",
    "script_executors",
    "sandbox_executors",
    "continuations",
    "speak_turns",
    "thinker_calls",
    "classifier_calls",
    "external_handlers",
}
NEW_ROOM = {"id", "organization_id", "metadata", "timers"}

# Each call's arguments, beside `call` and `organization_id`.
CALLS: dict[str, set[str]] = {
    "process_inbound": {"message", "room_id", "defer_delivery"},
    "parse_voice_session": {"session", "channel_id", "metadata"},
    "emit_protocol_trace": {"trace"},
    "delivery.cancel": {"of", "reason", "timeout_ms"},
    "delivery.wait": {"of"},
    "regenerate_response": {"room_id", "trigger_id"},
    "regenerate_target": {"room_id"},
    "send_event": {
        "room_id",
        "channel_id",
        "content",
        "event_type",
        "participant_id",
        "visibility",
        "response_visibility",
        "addressed_to",
        "parent_event_id",
        "idempotency_key",
        "metadata",
        "chain_depth",
        "standalone",
    },
    "post": {
        "room_id",
        "content",
        "participant_id",
        "addressed_to",
        "metadata",
        "channel_id",
        "idempotency_key",
        "chain_depth",
    },
    "commit_event": {"room_id", "event"},
    "update_event": {"room_id", "event_id", "content", "source", "metadata"},
    "delete_event": {"room_id", "event_id", "cascade_replies"},
    "create_room": {"room", "orchestration", "recorders"},
    "attach_channel": {
        "room_id",
        "channel_id",
        "category",
        "access",
        "visibility",
        "muted",
        "output_muted",
        "metadata",
        "participant_id",
    },
    "detach_channel": {"room_id", "channel_id"},
    "mute": {"room_id", "channel_id"},
    "unmute": {"room_id", "channel_id"},
    "set_access": {"room_id", "channel_id", "access"},
    "update_binding_metadata": {"room_id", "channel_id", "metadata"},
    "set_visibility": {"room_id", "channel_id", "visibility"},
    "close_room": {"room_id"},
    "pause_room": {"room_id"},
    "resume_room": {"room_id"},
    "reopen_room": {"room_id"},
    "send_greeting": {"room_id", "channel_id", "agent_id", "greeting"},
    "agent.build_identity_block": {"channel_id", "language"},
    "archive_room": {"room_id"},
    "check_timers": {"room_id"},
    "get_room": {"room_id"},
    "get_binding": {"room_id", "channel_id"},
    "list_bindings": {"room_id"},
    "list_members": {"room_id", "include_left"},
    "get_timeline": {
        "room_id",
        "offset",
        "limit",
        "visibility_filter",
        "after_index",
        "before_index",
        "newest_first",
        "include_blocked",
    },
    "check_all_timers": set(),
    "set_room_timers": {"room_id", "timers"},
    "set_agent_response_policy": {"room_id", "policy"},
    "register_channel": {"channel"},
    "unregister_channel": {"channel_id"},
    "register_hook": {"hook"},
    "add_room_hook": {"room_id", "hook"},
    "remove_room_hook": {"room_id", "name"},
    "subscribe_room": {"room_id", "subscriber", "types", "gate", "hold_gate"},
    "realtime_backend.publish_to_room": {"room_id", "type", "user_id", "data", "id"},
    "locks.read": set(),
    "publish_typing": {"room_id", "user_id", "is_typing"},
    "mute_output": {"room_id", "channel_id"},
    "unmute_output": {"room_id", "channel_id"},
    "process_delivery_status": {"status"},
    "process_webhook": {"meta", "channel_id"},
    "deliver": {
        "room_id",
        "content",
        "channel_id",
        "strategy",
        "metadata",
        "addressed_to",
        "idempotency_key",
        "session_id",
        "chain_depth",
        "instruction",
        "report",
        "silent",
        *CALL_MEMBERS,
    },
    "cancel_delivery": {"key", "reason"},
    "steer": {"channel_id", "directive", "room_id"},
    "acp.cancel": {"channel_id", "room_id"},
    "acp.close": {"channel_id"},
    "agent.direct_prompt": {"room_id", "channel_id", "event"},
    "agent.extra_tools": {"channel_id"},
    "channel.provider": {"channel_id"},
    "channel.read": {"channel_id"},
    "agent.replace_extra_tool": {"channel_id", "index", "definition"},
    "close": set(),
    "enter": set(),
}
CALLS |= STORE_ARGUMENTS | READ_MARKER_ARGUMENTS | TASK_ARGUMENTS | MEMBER_ARGUMENTS
CALLS |= INPUT_ARGUMENTS
CALLS |= VERIFICATION_ARGUMENTS
CALLS |= STRATEGY_ARGUMENTS
CALLS |= ROUTING_ARGUMENTS | ADDRESSING_ARGUMENTS
CALLS |= HANDOFF_ARGUMENTS
CALLS |= DELEGATE_TOOL_ARGUMENTS
CALLS |= DISCUSSION_ARGUMENTS
CALLS |= EXECUTOR_ARGUMENTS | KIT_EXECUTOR_ARGUMENTS | BELOW_KIT_ARGUMENTS | VOICE_ARGUMENTS
CALLS |= CONFERENCE_ARGUMENTS | REALTIME_ARGUMENTS
CALLS |= VIDEO_ARGUMENTS | RECORDING_ARGUMENTS | AV_ARGUMENTS | CLOCK_ARGUMENTS
CALLS |= MCP_HOST_ARGUMENTS
CALLS |= SKILL_REGISTRY_ARGUMENTS
CALLS |= HOST_ARGUMENTS
CALLS |= SOURCE_ARGUMENTS | CAPTURE_ARGUMENTS | FOCUS_ARGUMENTS
CALLS |= TRACE_ARGUMENTS | AUDIT_ARGUMENTS
CALLS |= DELIVERY_ARGUMENTS | TOOL_CONTEXT_ARGUMENTS
CALLS |= WEBSOCKET_ARGUMENTS
CALLS["stt.duplex_turn"] = {"updates"}
CALLS["stt.played_prefix"] = {"text", "marks", "played_ms"}
CALLS["stt.committed_deltas"] = {"hypotheses"}
CALLS["stt.transcribe_stream"] = {"reply", "language"}
STEPS = {
    "await": {"await", "expect"},
    "concurrent": {"concurrent"},
    "wait_for": {"wait_for", "after", "pending", "times"},
}
STEPS["cancel"] = {"cancel"}
STEPS["close_while_pending"] = {"close_while_pending", "as"}
STEPS["close_cut_at"] = {"close_cut_at"}
STEPS["restart_process"] = {"restart_process"}
STEPS |= {"open": {"open"}, "idle": {"idle"}, "wait_for_lock": {"wait_for_lock", "waiters"}}
STEPS |= {"lock_releases": {"lock_releases"}}
STEPS |= {"acp_disconnect": {"acp_disconnect"}}
STEPS |= {"under_lock": {"under_lock", "do", "until"}}
STEPS |= {"store_fault": {"store_fault", "fail", "gate", "in_place", "room_id"}}


def unknown_members(scenario: Mapping[str, Any]) -> list[str]:
    """Every member of *scenario* the runner does not know, as ``path: member``."""
    found: list[str] = []
    _members(scenario, TOP, "$", found)
    setup = scenario.get("setup", {})
    _members(setup, SETUP, "setup", found)
    _kit(setup.get("kit", {}), found)
    _identity(setup, found)
    for position, channel in enumerate(setup.get("channels", [])):
        _channel(channel, f"setup.channels[{position}]", found)
    for position, room in enumerate(setup.get("rooms", [])):
        path = f"setup.rooms[{position}]"
        _members(room, ROOM, path, found)
        for index, binding in enumerate(room.get("bindings", [])):
            _members(binding, BINDING, f"{path}.bindings[{index}]", found)
    for position, hook in enumerate(setup.get("hooks", [])):
        _hook(hook, f"setup.hooks[{position}]", found)
    for position, strategy in enumerate(setup.get("strategies", [])):
        _strategy(strategy, f"setup.strategies[{position}]", found)
    for position, process in enumerate(setup.get("processes", [])):
        _members(process, PROCESS, f"setup.processes[{position}]", found)
        if process.get("store", "shared") not in ("shared", "own"):
            found.append(f"setup.processes[{position}].store: neither shared nor own")
    _executors(setup, found)
    _event_handlers(setup, found)
    _sources(setup, found)
    for position, source in enumerate(setup.get("capture_sources", [])):
        _members(source, CAPTURE_SOURCE, f"setup.capture_sources[{position}]", found)
    for position, step in enumerate(scenario.get("steps", [])):
        _step(step, f"steps[{position}]", found)
    expect = scenario.get("expect", {})
    _members(expect, EXPECT, "expect", found)
    for label, outcomes in expect.get("actions", {}).items():
        listed = outcomes.get("$unordered", []) if isinstance(outcomes, dict) else outcomes
        for index, outcome in enumerate(listed):
            _outcome(outcome, f"expect.actions.{label}[{index}]", found)
    return found


def _kit(kit: Mapping[str, Any], found: list[str]) -> None:
    """The members of the setup's ``kit``, and of the records it holds."""
    _members(kit, KIT, "setup.kit", found)
    records = {
        "delivery_backend": DELIVERY_BACKEND,
        "lock_manager": LOCK_MANAGER,
        "inbound_rate_limit": RATE_LIMIT,
        "persistence_policy": PERSISTENCE_POLICY,
        "media_resolver": MEDIA_RESOLVER,
        "attached_media": ATTACHED_MEDIA,
        "turn_timeouts": TURN_TIMEOUTS,
        "task_runner": TASK_RUNNER,
        "realtime": REALTIME_BACKEND,
        "delivery_strategy": STRATEGY_MEMBERS,
    }
    for record, members in records.items():
        if record in kit:
            _members(kit[record], members, f"setup.kit.{record}", found)
    strategy = kit.get("delivery_strategy", {})
    if "delivery_strategy" in kit and strategy.get("kind") not in STRATEGY_KINDS:
        found.append("setup.kit.delivery_strategy.kind: not a kind of strategy")


def _executors(setup: Mapping[str, Any], found: list[str]) -> None:
    """The members of the setup's executors."""
    for position, executor in enumerate(setup.get("executors", [])):
        path = f"setup.executors[{position}]"
        _members(executor, EXECUTOR, path, found)
        for key, members in (
            ("attached_media", ATTACHED_MEDIA),
            ("media_resolver", MEDIA_RESOLVER),
        ):
            if key in executor:
                _members(executor[key], members, f"{path}.{key}", found)
        for member in ("hooks", "room_hooks"):
            for index, hook in enumerate(executor.get(member, [])):
                # An executor defines its hooks by name (RFC §10.6.6).
                _hook(hook, f"{path}.{member}[{index}]", found, HOOK - {"as"})


def _event_handlers(setup: Mapping[str, Any], found: list[str]) -> None:
    """The members of the setup's framework-event handlers, and of their
    reactions."""
    for position, handler in enumerate(setup.get("event_handlers", [])):
        _event_handler(handler, f"setup.event_handlers[{position}]", found)


def _event_handler(handler: Mapping[str, Any], path: str, found: list[str]) -> None:
    """The members of one framework-event handler, of its reactions, and of
    the handlers they register."""
    _members(handler, EVENT_HANDLER, path, found)
    for index, reaction in enumerate(handler.get("reactions", [])):
        at = f"{path}.reactions[{index}]"
        _members(reaction, EVENT_HANDLER_REACTION, at, found)
        _members(reaction.get("when", {}), {"room_id"}, f"{at}.when", found)
        for number, registered in enumerate(reaction.get("registers", [])):
            _event_handler(registered, f"{at}.registers[{number}]", found)
        for number, action in enumerate(reaction.get("do", [])):
            _call(action, {"as", "expect"}, f"{at}.do[{number}]", found)
        if "spawn" in reaction:
            _members(reaction["spawn"], SPAWN, f"{at}.spawn", found)
            for number, action in enumerate(reaction["spawn"].get("do", [])):
                _call(action, {"as", "expect"}, f"{at}.spawn.do[{number}]", found)


def _sources(setup: Mapping[str, Any], found: list[str]) -> None:
    """The members of the setup's scripted sources, and of their reactions."""
    for position, source in enumerate(setup.get("sources", [])):
        _source(source, f"setup.sources[{position}]", found)


def _source(source: Mapping[str, Any], path: str, found: list[str]) -> None:
    """The members of a scripted source, and of its reactions: its start's
    connect, emit and fail once its actions ran (README, ``sources``)."""
    _members(source, SCRIPTED_SOURCE, path, found)
    for index, reaction in enumerate(source.get("start", [])):
        at = f"{path}.start[{index}]"
        _members(reaction, SOURCE_START_REACTION, at, found)
        actions = {key: value for key, value in reaction.items() if key in REACTION}
        _reaction(actions, at, found)
    for kind in ("stop", "healthcheck"):
        for index, reaction in enumerate(source.get(kind, [])):
            _reaction(reaction, f"{path}.{kind}[{index}]", found)


def _strategy(strategy: Mapping[str, Any], path: str, found: list[str]) -> None:
    """The members of a scripted strategy, and of its install and uninstall."""
    _members(strategy, STRATEGY, path, found)
    if "loop" in strategy:
        _members(strategy["loop"], LOOP, f"{path}.loop", found)
    if "supervisor" in strategy:
        _members(strategy["supervisor"], SUPERVISOR, f"{path}.supervisor", found)
    if "swarm" in strategy:
        _members(strategy["swarm"], SWARM, f"{path}.swarm", found)
    if "pipeline" in strategy:
        _members(strategy["pipeline"], PIPELINE, f"{path}.pipeline", found)
    if "discussion" in strategy:
        _members(strategy["discussion"], DISCUSSION_MEMBERS, f"{path}.discussion", found)
        dispatch = strategy["discussion"].get("dispatch", {})
        if "classifier" in dispatch:
            at = f"{path}.discussion.dispatch"
            _members(dispatch, CLASSIFIER_DISPATCH_MEMBERS, at, found)
            found.extend(f"{at}: {problem}" for problem in classifier_dispatch_problems(dispatch))
        else:
            _members(dispatch, DISPATCH_MEMBERS, f"{path}.discussion.dispatch", found)
    for member, known in (("install", STRATEGY_STEP), ("uninstall", STRATEGY_UNINSTALL)):
        step = strategy.get(member, {})
        _members(step, known, f"{path}.{member}", found)
        for index, action in enumerate(step.get("do", [])):
            _call(action, {"as", "expect"}, f"{path}.{member}.do[{index}]", found)


def _identity(setup: Mapping[str, Any], found: list[str]) -> None:
    """The members of the scripted resolver and the identity hooks (§11)."""
    resolver = setup.get("kit", {}).get("identity_resolver")
    if resolver is not None:
        _members(resolver, RESOLVER, "setup.kit.identity_resolver", found)
        for index, answer in enumerate(resolver.get("answers", [])):
            path = f"setup.kit.identity_resolver.answers[{index}]"
            _members(answer, RESOLVER_ANSWER, path, found)
            _members(answer.get("when", {}), RESOLVER_WHEN, f"{path}.when", found)
    for position, hook in enumerate(setup.get("identity_hooks", [])):
        path = f"setup.identity_hooks[{position}]"
        _members(hook, IDENTITY_HOOK, path, found)
        for index, reaction in enumerate(hook.get("reactions", [])):
            _members(reaction, IDENTITY_REACTION, f"{path}.reactions[{index}]", found)
            _members(reaction.get("when", {}), WHEN, f"{path}.reactions[{index}].when", found)


def _raises_native(value: Any, path: str, found: list[str]) -> None:
    """A tool's ``raises_native``: a built-in class's ``kind`` and a ``message``."""
    _members(value, RAISES, path, found)
    if isinstance(value, Mapping) and value.get("kind") not in NATIVE_KINDS:
        found.append(f"{path}.kind: not a built-in class the runner raises")


def _members(value: Any, known: set[str], path: str, found: list[str]) -> None:
    if not isinstance(value, Mapping):
        found.append(f"{path}: not an object")
        return
    found.extend(f"{path}: {member}" for member in value if member not in known)


def _acp_directories(spec: Mapping[str, Any], path: str, found: list[str]) -> None:
    directories = spec.get("additional_directories")
    if "additional_directories" in spec and (
        not isinstance(directories, list) or any(not isinstance(item, str) for item in directories)
    ):
        found.append(f"{path}.additional_directories: expected an array of strings")


def _acp_thinking(spec: Mapping[str, Any], path: str, found: list[str]) -> None:
    for key in ("publish_thinking_text", "publish_tool_call_text"):
        if key in spec and not isinstance(spec[key], bool):
            found.append(f"{path}.{key}: expected a boolean")
    for index, prompt in enumerate(spec.get("agent", {}).get("prompts", [])):
        for gate in ("after_updates_gate", "before_reply_gate"):
            if gate in prompt and not isinstance(prompt[gate], str):
                found.append(f"{path}.agent.prompts[{index}].{gate}: expected a gate name")


def _acp_context(spec: Mapping[str, Any], path: str, found: list[str]) -> None:
    for key in ("name", "role", "description"):
        if spec.get(key) is not None and not isinstance(spec[key], str):
            found.append(f"{path}.{key}: expected a string or null")
    if spec.get("instructions") is not None and not isinstance(spec["instructions"], str):
        found.append(f"{path}.instructions: expected a string or null")
    if "room_history" in spec and (
        type(spec["room_history"]) is not int or spec["room_history"] < 0
    ):
        found.append(f"{path}.room_history: expected a nonnegative integer")
    if "context_contributor" in spec:
        found.extend(context_problems(spec["context_contributor"], f"{path}.context_contributor"))


def _acp(spec: Mapping[str, Any], path: str, found: list[str]) -> None:
    _members(
        spec,
        {
            "cwd",
            "agent",
            "session_config",
            "transport",
            "additional_directories",
            "mcp_servers",
            "publish_thinking_text",
            "publish_tool_call_text",
            "external_tool_handler",
            "room_history",
            "context_contributor",
            "instructions",
            "name",
            "role",
            "description",
            "process",
            "reach",
            "env",
            "inherit_env",
            "authentication_method",
        },
        path,
        found,
    )
    if "process" in spec:
        _members(spec["process"], {"args", "says"}, f"{path}.process", found)
    if spec.get("reach", "both") not in ("both", "neither"):
        found.append(f"{path}.reach: expected both or neither")
    if spec.get("reach") == "both" and "process" not in spec:
        found.append(f"{path}.reach: both needs a process")
    if "external_tool_handler" in spec:
        found.extend(
            handler_problems(spec["external_tool_handler"], f"{path}.external_tool_handler")
        )
    _acp_context(spec, path, found)
    _acp_directories(spec, path, found)
    _acp_thinking(spec, path, found)
    if "mcp_servers" in spec:
        found.extend(mcp_problems(spec["mcp_servers"], f"{path}.mcp_servers"))
    transport = spec.get("transport", {})
    _members(transport, {"refuse_prompt", "provides_usage_metadata"}, f"{path}.transport", found)
    if not isinstance(transport.get("provides_usage_metadata", False), bool):
        found.append(f"{path}.transport.provides_usage_metadata: expected a boolean")
    for index, refusal in enumerate(transport.get("refuse_prompt", [])):
        if refusal is not None:
            _members(refusal, ACP_REFUSAL, f"{path}.transport.refuse_prompt[{index}]", found)
    agent = spec.get("agent", {})
    _members(agent, ACP_AGENT, f"{path}.agent", found)
    _members(agent.get("initialize", {}), ACP_INITIALIZE, f"{path}.agent.initialize", found)
    capabilities = agent.get("initialize", {}).get("mcp_capabilities", {})
    if not isinstance(capabilities, dict) or any(
        key not in {"http", "sse"} or not isinstance(value, bool)
        for key, value in capabilities.items()
    ):
        found.append(f"{path}.agent.initialize.mcp_capabilities: expected http/sse booleans")
    for index, prompt in enumerate(agent.get("prompts", [])):
        _members(prompt, ACP_PROMPT, f"{path}.agent.prompts[{index}]", found)
        after = prompt.get("after_reply", {})
        _members(after, ACP_AFTER_REPLY, f"{path}.agent.prompts[{index}].after_reply", found)
        found.extend(permission_problems(after, f"{path}.agent.prompts[{index}].after_reply"))
        if "meta" in prompt and not isinstance(prompt["meta"], dict):
            found.append(f"{path}.agent.prompts[{index}].meta: expected an object")
        found.extend(permission_problems(prompt, f"{path}.agent.prompts[{index}]"))
    for kind in ("new_sessions", "set_config_options", "close_sessions"):
        for index, reply in enumerate(agent.get(kind, [])):
            _members(reply, ACP_SESSION_REPLY, f"{path}.agent.{kind}[{index}]", found)


def _channel(channel: Mapping[str, Any], path: str, found: list[str]) -> None:
    _members(channel, CHANNEL, path, found)
    if "platform" in channel:
        found.extend(platform_problems(channel, path))
    if "websocket" in channel:
        found.extend(websocket_problems(channel, path))
    if "enable_planning" in channel and not isinstance(channel["enable_planning"], bool):
        found.append(f"{path}.enable_planning: expected a boolean")
    if "update_binding" in channel:
        update = channel["update_binding"]
        _members(update, {"fail"}, f"{path}.update_binding", found)
        if (
            isinstance(update, Mapping)
            and "fail" in update
            and not isinstance(update["fail"], str)
        ):
            found.append(f"{path}.update_binding.fail: expected a string")
    for kind in (
        "parse",
        "on_event",
        "deliver",
        "deliver_stream",
        "deliver_cut",
        "on_room_attached",
        "on_room_detached",
        "close",
    ):
        for index, reaction in enumerate(channel.get(kind, [])):
            at = f"{path}.{kind}[{index}]"
            _reaction(reaction, at, found, unchecked=UNCHECKED_RECORDS.get(kind, frozenset()))
    if "realtime" in channel:
        _realtime(channel["realtime"], f"{path}.realtime", found)
    if channel.get("model") is not None:
        _model(channel["model"], f"{path}.model", found)
    if "acp" in channel:
        _acp(channel["acp"], f"{path}.acp", found)
    if "fallback_model" in channel:
        _model(channel["fallback_model"], f"{path}.fallback_model", found)
    if "router" in channel:
        _ai_router(channel["router"], f"{path}.router", found)
    if "retry_policy" in channel:
        _members(channel["retry_policy"], RETRY_POLICY, f"{path}.retry_policy", found)
    for index, tool in enumerate(channel.get("tools", [])):
        _members(tool, TOOL, f"{path}.tools[{index}]", found)
        if "host_calls" in tool:
            _host_calls(tool["host_calls"], f"{path}.tools[{index}].host_calls", found)
        if "raises" in tool:
            _members(tool["raises"], RAISES, f"{path}.tools[{index}].raises", found)
        if "raises_native" in tool:
            _raises_native(tool["raises_native"], f"{path}.tools[{index}].raises_native", found)
    if "tool_policy" in channel:
        _tool_policy(channel["tool_policy"], f"{path}.tool_policy", found)
    _mcp_servers(channel.get("mcp_servers", []), f"{path}.mcp_servers", found)
    if "addresses" in channel:
        _members(channel["addresses"], ADDRESSES, f"{path}.addresses", found)
    if "addressing" in channel:
        _members(channel["addressing"], ADDRESSING, f"{path}.addressing", found)
    if "agent" in channel:
        _members(channel["agent"], AGENT, f"{path}.agent", found)
    if "memory" in channel:
        _memory(channel["memory"], f"{path}.memory", found)
    _channel_settings(channel, path, found)
    _declarations(channel, path, found)
    found.extend(continuation_problems(channel, path))
    found.extend(speaking_problems(channel, path))
    found.extend(thinking_problems(channel, path))
    if "external_tool_handler" in channel:
        found.extend(
            handler_problems(channel["external_tool_handler"], f"{path}.external_tool_handler")
        )


_STREAM_ONLY_FIELDS = (
    "thinking",
    "stream",
    "done",
    "usage_at_start",
    "before_done_gate",
    "failure_after_calls",
    "failure_after_done",
)
"""A round's fields only a structured stream writes; ``deltas`` aside."""


def _declarations(channel: Mapping[str, Any], path: str, found: list[str]) -> None:
    """What a channel declares beside its reactions (README, Setup and
    Scripted agents): its default stream reader and its cut's reactions on a
    streaming channel, its room turns' steering and serializing given
    together on a channel that is no scripted agent, an agent's intents
    lists and how it is served."""
    for member in ("default_deliver_stream", "deliver_cut"):
        if member in channel and channel.get("streams") is not True:
            found.append(f"{path}.{member}: requires streams")
    if channel.get("default_deliver_stream", True) is not True:
        found.append(f"{path}.default_deliver_stream: true or absent")
    if "default_deliver_stream" in channel:
        for member in ("deliver_stream", "reads_usage", "reads_loop_end"):
            if member in channel:
                found.append(f"{path}.{member}: the default reader reads the stream itself")
    steering = {"steers_room_turns", "serializes_room_turns"} & set(channel)
    if steering and ("model" in channel or len(steering) != 2):
        found.append(f"{path}: steers_room_turns and serializes_room_turns go together, no agent")
    for flag in ("steers_room_turns", "serializes_room_turns", "tool_call_intents_required"):
        if flag in channel and not isinstance(channel[flag], bool):
            found.append(f"{path}.{flag}: expected a boolean")
    only = channel.get("tool_call_intents_only", [])
    if not isinstance(only, list) or not all(isinstance(name, str) for name in only):
        found.append(f"{path}.tool_call_intents_only: expected tool names")
    serving = channel.get("serving")
    if "serving" in channel and serving not in ("both", "neither"):
        found.append(f"{path}.serving: both or neither")
    if serving == "both" and "router" not in channel:
        found.append(f"{path}.serving: both needs a router")
    agents_own = (
        "tool_call_intents_required",
        "tool_call_intents_only",
        "serving",
        "tool_handler",
    )
    for member in agents_own:
        if member in channel and "model" not in channel:
            found.append(f"{path}.{member}: a scripted agent's")
    if channel.get("tool_handler", False) is not False:
        found.append(f"{path}.tool_handler: false or absent")


def _mcp_servers(servers: Any, path: str, found: list[str]) -> None:
    """The members of an agent's or a realtime channel's MCP servers."""
    for index, server in enumerate(servers):
        _members(server, MCP_SERVER, f"{path}[{index}]", found)
        if "process" in server:
            _members(server["process"], {"args"}, f"{path}[{index}].process", found)
            if "label" not in server:
                found.append(f"{path}[{index}].process: needs a label")
        for position, tool in enumerate(server.get("tools", [])):
            _members(tool, MCP_TOOL, f"{path}[{index}].tools[{position}]", found)


def _conference_tools(call: Mapping[str, Any], path: str, found: list[str]) -> None:
    """The members of a conference's tool scripts and of its MCP servers."""
    tools = call.get("tools", {})
    for name, tool in tools.items() if isinstance(tools, Mapping) else ():
        if not isinstance(tool, Mapping):
            continue
        _members(tool, CONFERENCE_TOOL, f"{path}.tools.{name}", found)
        if "delegate" in tool:
            _members(tool["delegate"], SCRIPT_DELEGATE, f"{path}.tools.{name}.delegate", found)
    _mcp_servers(call.get("mcp_servers", []), f"{path}.mcp_servers", found)


def _realtime(realtime: Mapping[str, Any], path: str, found: list[str]) -> None:
    """A realtime channel's members, its tools', its policy's, its backend's,
    its injection result's and its pipeline's."""
    known = REALTIME | SESSION_MEMBERS | READS_MEMBERS | CAPTURE_MEMBERS | STATE_MEMBERS
    _members(realtime, known, path, found)
    if "on_usage" in realtime:
        _members(realtime["on_usage"], ON_USAGE_MEMBERS, f"{path}.on_usage", found)
    for name, tool in realtime.get("tools", {}).items():
        _members(tool, REALTIME_TOOL, f"{path}.tools.{name}", found)
        if "delegate" in tool:
            _members(tool["delegate"], SCRIPT_DELEGATE, f"{path}.tools.{name}.delegate", found)
    _mcp_servers(realtime.get("mcp_servers", []), f"{path}.mcp_servers", found)
    if isinstance(realtime.get("inject_result"), dict):
        _members(realtime["inject_result"], INJECT_RESULT_MEMBERS, f"{path}.inject_result", found)
    for index, answer in enumerate(realtime.get("inject_script", [])):
        where = f"{path}.inject_script[{index}]"
        _members(answer, INJECT_ANSWER_MEMBERS, where, found)
        if isinstance(answer.get("result"), dict):
            _members(answer["result"], INJECT_RESULT_MEMBERS, f"{where}.result", found)
    if "pipeline" in realtime:
        _members(realtime["pipeline"], PIPELINE_MEMBERS, f"{path}.pipeline", found)
    if "tool_policy" in realtime:
        _tool_policy(realtime["tool_policy"], f"{path}.tool_policy", found)
    if "human_input" in realtime:
        _human_input(realtime["human_input"], f"{path}.human_input", found)
    reasoning = realtime.get("reasoning", {})
    _members(reasoning, REASONING, f"{path}.reasoning", found)
    for index, run in enumerate(reasoning.get("runs", [])):
        for position, action in enumerate(run):
            where = f"{path}.reasoning.runs[{index}][{position}]"
            _members(action, BACKEND_ACTION, where, found)
            if "delegate" in action:
                _members(action["delegate"], REALTIME_DELEGATE, f"{where}.delegate", found)
    if "agent" in reasoning:
        _channel(reasoning["agent"], f"{path}.reasoning.agent", found)


def _tool_policy(policy: Any, path: str, found: list[str]) -> None:
    """Reject unknown members inside each role as well as the base policy."""
    _members(policy, POLICY, path, found)
    if not isinstance(policy, Mapping):
        return
    overrides = policy.get("role_overrides", {})
    if not isinstance(overrides, Mapping):
        found.append(f"{path}.role_overrides: not an object")
        return
    for role, override in overrides.items():
        _members(override, ROLE_OVERRIDE, f"{path}.role_overrides.{role}", found)


def _channel_settings(channel: Mapping[str, Any], path: str, found: list[str]) -> None:
    """The members of a channel's verbs, per-room configs, skills and human input."""
    for verb, spec in channel.get("verbs", {}).items():
        _members(spec, VERB, f"{path}.verbs.{verb}", found)
        for index, action in enumerate(spec.get("do", [])):
            _call(action, {"as", "expect"}, f"{path}.verbs.{verb}.do[{index}]", found)
    for room_id, config in channel.get("config_provider", {}).items():
        path_of = f"{path}.config_provider.{room_id}"
        if isinstance(config, list):
            for turn, given in enumerate(config):
                _turn_config(given or {}, f"{path_of}[{turn}]", found)
        else:
            _turn_config(config or {}, path_of, found)
    _skills(channel.get("skills", []), f"{path}.skills", found)
    if "sandbox" in channel:
        _sandbox(channel["sandbox"], f"{path}.sandbox", found)
    if "script_executor" in channel:
        executor = channel["script_executor"]
        _members(executor, {"result", "raises"}, f"{path}.script_executor", found)
        for key, allowed in {
            "result": {"exit_code", "stdout", "stderr", "success", "metadata"},
            "raises": {"kind", "message"},
        }.items():
            if isinstance(executor, Mapping) and key in executor:
                _members(executor[key], allowed, f"{path}.script_executor.{key}", found)
    if "human_input" in channel:
        _human_input(channel["human_input"], f"{path}.human_input", found)


def _human_input(human: Mapping[str, Any], path: str, found: list[str]) -> None:
    """The members of an agent's or a realtime channel's human input."""
    _members(human, HUMAN_INPUT, path, found)
    for index, tool in enumerate(human.get("tools", [])):
        _members(tool, HUMAN_TOOL, f"{path}.tools[{index}]", found)


def _sandbox(value: Any, path: str, found: list[str]) -> None:
    _members(value, {"tools", "result", "raises"}, path, found)
    if not isinstance(value, Mapping):
        return
    tools = value.get("tools", [])
    if not isinstance(tools, list):
        found.append(f"{path}.tools: not an array")
    else:
        for index, tool in enumerate(tools):
            place = f"{path}.tools[{index}]"
            _members(tool, {"name", "description", "parameters"}, place, found)
            if not isinstance(tool, Mapping):
                continue
            if not isinstance(tool.get("name"), str):
                found.append(f"{place}.name: not a string")
            for key, kind in (("description", str), ("parameters", Mapping)):
                if key in tool and not isinstance(tool[key], kind):
                    found.append(f"{place}.{key}: invalid type")
    for key, allowed in {
        "result": {"exit_code", "output", "error", "metadata"},
        "raises": {"kind", "message"},
    }.items():
        if key in value:
            _members(value[key], allowed, f"{path}.{key}", found)
    if isinstance(value.get("raises"), Mapping):
        for key in ("kind", "message"):
            if not isinstance(value["raises"].get(key), str):
                found.append(f"{path}.raises.{key}: not a string")
    if isinstance(value.get("result"), Mapping):
        result = value["result"]
        if type(result.get("exit_code")) is not int:
            found.append(f"{path}.result.exit_code: not an integer")
        for key, kind in (("output", str), ("error", str), ("metadata", Mapping)):
            if key in result and not isinstance(result[key], kind):
                found.append(f"{path}.result.{key}: invalid type")


def _turn_config(config: Mapping[str, Any], path: str, found: list[str]) -> None:
    _members(config, TURN_CONFIG, path, found)
    _turn_tool_bounds(config.get("tool_timeouts_ms"), f"{path}.tool_timeouts_ms", found)
    for index, tool in enumerate(config.get("tools") or []):
        _members(tool, TURN_TOOL, f"{path}.tools[{index}]", found)
    for index, tool in enumerate(config.get("tool_handler", [])):
        _members(tool, TOOL, f"{path}.tool_handler[{index}]", found)
        if "host_calls" in tool:
            _host_calls(tool["host_calls"], f"{path}.tool_handler[{index}].host_calls", found)
    _skills(config.get("skills", []), f"{path}.skills", found)


def _turn_tool_bounds(bounds: Any, path: str, found: list[str]) -> None:
    if bounds is None:
        return
    if not isinstance(bounds, Mapping):
        found.append(f"{path}: expected an object or null")
        return
    for name, bound in bounds.items():
        if bound is not None and (type(bound) is not int or bound < 0):
            found.append(f"{path}.{name}: expected nonnegative integer milliseconds or null")


def _skills(skills: list[Mapping[str, Any]], path: str, found: list[str]) -> None:
    for index, skill in enumerate(skills):
        _members(skill, SKILL, f"{path}[{index}]", found)
        if "in_memory" in skill and not isinstance(skill["in_memory"], bool):
            found.append(f"{path}[{index}].in_memory: expected a boolean")


def _memory(memory: Mapping[str, Any], path: str, found: list[str]) -> None:
    _members(memory, MEMORY, path, found)
    for index, message in enumerate(memory.get("messages", [])):
        _members(message, MEMORY_MESSAGE | {"metadata"}, f"{path}.messages[{index}]", found)
        if "metadata" in message and not isinstance(message["metadata"], Mapping):
            found.append(f"{path}.messages[{index}].metadata: expected an object")
    for index, answer in enumerate(memory.get("compacts", [])):
        if answer is None:
            continue
        _members(answer, MEMORY_COMPACTION, f"{path}.compacts[{index}]", found)
        for at, message in enumerate(answer.get("messages", [])):
            _members(message, MEMORY_MESSAGE, f"{path}.compacts[{index}].messages[{at}]", found)
    if "budget_aware" in memory:
        _members(memory["budget_aware"], BUDGET_AWARE, f"{path}.budget_aware", found)
    if "compacting" in memory:
        _members(memory["compacting"], COMPACTING, f"{path}.compacting", found)
    if "summarizing" in memory:
        _members(memory["summarizing"], SUMMARIZING, f"{path}.summarizing", found)
    if "summarizer" in memory:
        _model(memory["summarizer"], f"{path}.summarizer", found)
    if "retrieval" in memory:
        _retrieval(memory["retrieval"], f"{path}.retrieval", found)


def _retrieval(retrieval: Mapping[str, Any], path: str, found: list[str]) -> None:
    _members(retrieval, RETRIEVAL, path, found)
    for index, source in enumerate(retrieval.get("sources", [])):
        _members(source, SOURCE, f"{path}.sources[{index}]", found)
        for position, result in enumerate(source.get("results", [])):
            _members(result, SOURCE_RESULT, f"{path}.sources[{index}].results[{position}]", found)


def _ai_router(router: Mapping[str, Any], path: str, found: list[str]) -> None:
    _members(router, AI_ROUTER, path, found)
    for name, model in router.get("models", {}).items():
        _model(model, f"{path}.models.{name}", found)


def _model(model: Mapping[str, Any], path: str, found: list[str]) -> None:
    _members(model, MODEL, path, found)
    if "streaming" in model and not isinstance(model["streaming"], bool):
        found.append(f"{path}.streaming: expected a boolean")
    for flag in ("stream_text_only", "refuses_images"):
        if flag in model and not isinstance(model[flag], bool):
            found.append(f"{path}.{flag}: expected a boolean")
    text_only = model.get("stream_text_only") is True
    if text_only and model.get("streaming") is True:
        found.append(f"{path}.stream_text_only: streams no structured stream")
    for index, round_ in enumerate(model.get("rounds", [])):
        _members(round_, MODEL_ROUND, f"{path}.rounds[{index}]", found)
        finish = round_.get("finish_reason")
        if finish is not None and finish not in _FINISH_REASONS:
            found.append(f"{path}.rounds[{index}].finish_reason: {finish!r} is not a stop reason")
        if model.get("streaming") is False:
            for field in (
                "deltas",
                "thinking",
                "stream",
                "done",
                "usage_at_start",
                "before_done_gate",
                "failure_after_calls",
                "failure_after_done",
            ):
                if field in round_:
                    found.append(f"{path}.rounds[{index}].{field}: requires streaming")
            if "whole_response" in round_ and ("fails" in round_ or "refuses" in round_):
                found.append(f"{path}.rounds[{index}]: whole_response cannot also fail")
        if text_only:
            for field in _STREAM_ONLY_FIELDS:
                if field in round_:
                    found.append(f"{path}.rounds[{index}].{field}: requires a structured stream")
        if "refuses" in round_:
            _members(round_["refuses"], REFUSES, f"{path}.rounds[{index}].refuses", found)
        _model_calls(round_, f"{path}.rounds[{index}]", found)


def _model_calls(round_: Mapping[str, Any], path: str, found: list[str]) -> None:
    for position, call in enumerate(round_.get("calls", [])):
        _model_call(call, f"{path}.calls[{position}]", found)
    for position, event in enumerate(round_.get("stream", [])):
        if "call" in event:
            _model_call(event["call"], f"{path}.stream[{position}].call", found)


def _model_call(call: Mapping[str, Any], path: str, found: list[str]) -> None:
    _members(call, MODEL_CALL, path, found)
    served = call.get("served")
    if served is None:
        return
    if not isinstance(served, Mapping):
        found.append(f"{path}.served: expected an object or null")
        return
    _members(served, {"result", "is_error"}, f"{path}.served", found)
    if "result" in served and not isinstance(served["result"], str):
        found.append(f"{path}.served.result: expected a string")
    if "is_error" in served and not isinstance(served["is_error"], bool):
        found.append(f"{path}.served.is_error: expected a boolean")


def _hook(hook: Mapping[str, Any], path: str, found: list[str], members: set[str] = HOOK) -> None:
    _members(hook, members, path, found)
    found.extend(speaking_hook_problems(hook, path))
    for index, reaction in enumerate(hook.get("reactions", [])):
        _reaction(
            reaction,
            f"{path}.reactions[{index}]",
            found,
            invalid_return=_invalid_return_kinds(hook),
            unchecked=frozenset({"event"}),
        )
    if "router" in hook:
        _router(hook["router"], f"{path}.router", found)


def _router(router: Mapping[str, Any], path: str, found: list[str]) -> None:
    _members(router, ROUTER, path, found)
    for index, rule in enumerate(router.get("rules", [])):
        _members(rule, ROUTING_RULE, f"{path}.rules[{index}]", found)
        conditions = rule.get("conditions", {})
        _members(conditions, CONDITIONS, f"{path}.rules[{index}].conditions", found)
        if "custom" in conditions:
            custom = conditions["custom"]
            _members(custom, CUSTOM, f"{path}.rules[{index}].conditions.custom", found)


def _invalid_return_kinds(hook: Mapping[str, Any]) -> frozenset[str]:
    """The unusable returns a hook's reaction may script: both on a SYNC
    BEFORE_BROADCAST hook, a MODIFY with no payload alone on a SYNC
    ON_TOOL_CALL or AFTER_TOOL_ROUND one, whose typed Rust callback returns no
    other (README, Reactions)."""
    if hook.get("execution", "sync") != "sync" or "router" in hook:
        return frozenset()
    if hook.get("trigger") == "before_broadcast":
        return frozenset({"no_result", "missing_payload"})
    if hook.get("trigger") in ("on_tool_call", "after_tool_round"):
        return frozenset({"missing_payload"})
    return frozenset()


def _reaction(
    reaction: Mapping[str, Any],
    path: str,
    found: list[str],
    *,
    invalid_return: frozenset[str] = frozenset(),
    unchecked: frozenset[str] = frozenset(),
) -> None:
    """A reaction's members; *unchecked*, the records its ``unchecked``
    may name, those it builds (README, Reactions)."""
    _members(reaction, REACTION, path, found)
    for name in reaction.get("unchecked", {}):
        if name not in unchecked:
            found.append(f"{path}.unchecked.{name}: no record this reaction builds")
    if "close_while_reading" in reaction:
        abandon = reaction["close_while_reading"]
        at = f"{path}.close_while_reading"
        if not isinstance(abandon, Mapping):
            found.append(f"{at}: expected gate names")
        else:
            _members(abandon, {"running", "closed"}, at, found)
            for key in ("running", "closed"):
                if not isinstance(abandon.get(key), str):
                    found.append(f"{at}.{key}: expected a gate name")
    if "invalid_result" in reaction:
        _invalid_return(reaction, path, found, kinds=invalid_return)
    if "spawn" in reaction:
        _members(reaction["spawn"], SPAWN, f"{path}.spawn", found)
        for index, action in enumerate(reaction["spawn"].get("do", [])):
            _call(action, {"as", "expect"}, f"{path}.spawn.do[{index}]", found)
    if "after_do_gate" in reaction and not isinstance(reaction["after_do_gate"], str):
        found.append(f"{path}.after_do_gate: expected a gate name")
    _members(reaction.get("when", {}), WHEN, f"{path}.when", found)
    _members(reaction.get("output", {}), OUTPUT, f"{path}.output", found)
    _provider_result(reaction.get("output", {}), f"{path}.output", found)
    _members(reaction.get("refuse", {}), REFUSE, f"{path}.refuse", found)
    _members(reaction.get("raises", {}), REACTION_RAISES, f"{path}.raises", found)
    if "raises" in reaction and reaction["raises"].get("kind") not in RAISED_KINDS:
        found.append(f"{path}.raises.kind: {reaction['raises'].get('kind')!r}")
    # A boolean, or another value, which says nothing (README, Reactions).
    retryable = reaction.get("raises", {}).get("retryable")
    if not isinstance(retryable, bool | int | float | str | None):
        found.append(f"{path}.raises.retryable: not a scalar")
    if "result" in reaction:
        _members(reaction["result"], RESULT, f"{path}.result", found)
        for index, item in enumerate(reaction["result"].get("injected_events", [])):
            _members(item, INJECTED, f"{path}.result.injected_events[{index}]", found)
    for member in ("do", "after_turn", "on_cut"):
        for index, action in enumerate(reaction.get(member, [])):
            extra = {"as", "expect", "own_task", "kit"}
            _call(action, extra, f"{path}.{member}[{index}]", found)


def _provider_result(output: Mapping[str, Any], path: str, found: list[str]) -> None:
    """Reject malformed receipts before a channel can turn them into a delivery failure."""
    if not isinstance(output, Mapping):
        return
    value = output.get("provider_result")
    if value is None:
        return
    at = f"{path}.provider_result"
    _members(value, PROVIDER_RESULT, at, found)
    if not isinstance(value, Mapping):
        return
    if not isinstance(value.get("success"), bool):
        found.append(f"{at}.success: a boolean is required")
    for key in ("provider_message_id", "error"):
        if value.get(key) is not None and not isinstance(value[key], str):
            found.append(f"{at}.{key}: not a string or null")
    if "metadata" in value and not isinstance(value["metadata"], Mapping):
        found.append(f"{at}.metadata: not an object")


def _invalid_return(
    reaction: Mapping[str, Any], path: str, found: list[str], *, kinds: frozenset[str]
) -> None:
    value = reaction["invalid_result"]
    at = f"{path}.invalid_result"
    _members(value, INVALID_RESULT, at, found)
    if not isinstance(value, Mapping):
        return
    if not kinds or any(key in reaction for key in ("result", "fail")):
        found.append(
            f"{at}: requires a SYNC BEFORE_BROADCAST or ON_TOOL_CALL hook without result or fail"
        )
    elif kinds == {"missing_payload"} and value != {"kind": "missing_payload"}:
        found.append(f"{at}: an ON_TOOL_CALL hook returns a bare missing_payload alone")
    if value.get("kind") not in ("no_result", "missing_payload"):
        found.append(f"{at}: unknown or missing kind")
    if value.get("kind") == "no_result" and set(value) != {"kind"}:
        found.append(f"{at}: no_result cannot carry side effects")
    for member in ("tasks", "observations", "injected_events"):
        if member in value and not isinstance(value[member], list):
            found.append(f"{at}.{member}: not an array")
            return
    for index, item in enumerate(value.get("injected_events", [])):
        _members(item, INJECTED, f"{at}.injected_events[{index}]", found)


def _step(step: Mapping[str, Any], path: str, found: list[str]) -> None:
    if "call" in step:
        _call(step, {"as", "after_gate", "background", "expect", "kit"}, path, found)
        return
    kinds = [kind for kind in STEPS if kind in step]
    if len(kinds) != 1:
        found.append(f"{path}: a step of no known kind: {sorted(step)}")
        return
    _members(step, STEPS[kinds[0]], path, found)
    if kinds[0] == "await" and "expect" in step:
        _outcome(step["expect"], f"{path}.expect", found)
    for index, call in enumerate(step.get("concurrent", [])):
        _call(call, {"as", "expect", "kit"}, f"{path}.concurrent[{index}]", found)
    for index, call in enumerate(step.get("do", [])):
        _call(call, {"as", "expect", "kit"}, f"{path}.do[{index}]", found)


def _call(call: Mapping[str, Any], extra: set[str], path: str, found: list[str]) -> None:
    name = call.get("call")
    if name not in CALLS:
        found.append(f"{path}: no call {name!r}")
        return
    _members(call, CALLS[name] | extra | {"call", "organization_id"}, path, found)
    if name == "mcp_session":
        found.extend(host_mcp_problems(call, path))
    if name == "conference.open":
        _conference_tools(call, path, found)
    if name == "skill_registry_session":
        found.extend(registry_problems(call, path))
        for index, operation in enumerate(call.get("operations", [])):
            if not isinstance(operation, Mapping):
                continue
            if operation.get("method") == "install_channel" and isinstance(
                operation.get("channel"), Mapping
            ):
                _channel(operation["channel"], f"{path}.operations[{index}].channel", found)
            if operation.get("method") == "room_call" and isinstance(
                operation.get("action"), Mapping
            ):
                if operation["action"].get("call") == "skill_registry_session":
                    found.append(f"{path}: a registry session cannot nest itself")
                else:
                    _call(operation["action"], set(), f"{path}.operations[{index}].action", found)
    if name == "declare_host_verb":
        handler = call.get("handler", {})
        _members(handler, HOST_HANDLER, f"{path}.handler", found)
        if "raises" in handler:
            _members(handler["raises"], RAISES, f"{path}.handler.raises", found)
    if "expect" in call:
        _outcome(call["expect"], f"{path}.expect", found)
    if name == "create_room":
        _members(call.get("room", {}), NEW_ROOM, f"{path}.room", found)
    if name == "delegate" and isinstance(call.get("on_complete"), Mapping):
        _members(call["on_complete"], ON_COMPLETE, f"{path}.on_complete", found)
    if name == "register_channel":
        _channel(call.get("channel", {}), f"{path}.channel", found)
    if name in ("websocket.register_connection", "connect_websocket"):
        found.extend(connection_problems(call, path))
    if name == "attach_source":
        _source(call.get("source", {}), f"{path}.source", found)
    if name == "register_hook":
        _hook(call.get("hook", {}), f"{path}.hook", found)
    if name == "kit_executor.hook":
        _hook(call.get("hook", {}), f"{path}.hook", found, HOOK - {"as", "needs_lock", "router"})
    if name == "kit_executor.room_hook":
        _hook(
            call.get("hook", {}),
            f"{path}.hook",
            found,
            (ROOM_HOOK - {"as", "needs_lock", "router"}) | {"timeout_ms"},
        )
    if name in ("add_room_hook", "hook_engine.add_room_hook", "kit_executor.add_owner_room_hook"):
        _hook(call.get("hook", {}), f"{path}.hook", found, ROOM_HOOK)
    if name in ("handoff_handler", "install_router"):
        _router(call.get("router", {}), f"{path}.router", found)
    if name == "save_conversation_state":
        for index, transition in enumerate(call.get("transitions", [])):
            _members(transition, TRANSITION, f"{path}.transitions[{index}]", found)


def _host_calls(script: Mapping[str, Any], path: str, found: list[str]) -> None:
    _members(script, HOST_CALLS_SCRIPT, path, found)
    if not isinstance(script, Mapping):
        return
    for index, call in enumerate(script.get("calls", [])):
        _members(call, HOST_CALL, f"{path}.calls[{index}]", found)


def _outcome(outcome: Any, path: str, found: list[str]) -> None:
    _members(outcome, OUTCOME, path, found)
    if isinstance(outcome, Mapping) and isinstance(outcome.get("error"), Mapping):
        _members(outcome["error"], ERROR, f"{path}.error", found)
