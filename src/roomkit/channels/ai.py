"""AI channel implementation.

This module defines :class:`AIChannel`, the intelligence channel that generates
responses using an AI provider.  Behaviour is composed from focused mixins:

- :class:`~._ai_events.AIEventsMixin` — ephemeral tool/thinking events
- :class:`~._ai_steering.AISteeringMixin` — mid-run steering directives
- :class:`~._ai_policy.AIToolPolicyMixin` — tool policy & skill gating
- :class:`~._ai_resilience.AIResilienceMixin` — retry / re-routing / compaction
- :class:`~._ai_context.AIContextMixin` — AI context building
- :class:`~._ai_tools.AIToolsMixin` — tool execution & dispatch
- :class:`~._ai_generation.AIGenerationMixin` — generation hook, telemetry, provider errors
- :class:`~._ai_streaming.AIStreamingMixin` — the tool loop every turn runs
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Collection, Mapping
from typing import TYPE_CHECKING, Any

from roomkit.channels._ai_context import AIContextMixin
from roomkit.channels._ai_events import AIEventsMixin
from roomkit.channels._ai_generation import AIGenerationMixin
from roomkit.channels._ai_loop_rules import (
    _EMPTY_RETRY_NUDGE as _EMPTY_RETRY_NUDGE,
)
from roomkit.channels._ai_loop_rules import (
    _FORCE_STOP_NUDGE as _FORCE_STOP_NUDGE,
)
from roomkit.channels._ai_policy import AIToolPolicyMixin
from roomkit.channels._ai_resilience import AIResilienceMixin
from roomkit.channels._ai_router import AIRouter, RouteRequest
from roomkit.channels._ai_speaking import AISpeakingMixin, speak_notes
from roomkit.channels._ai_steering import AISteeringMixin
from roomkit.channels._ai_streaming import AIStreamingMixin
from roomkit.channels._ai_thinking import AIThinkingMixin
from roomkit.channels._ai_tools import AIToolsMixin
from roomkit.channels._author_images import DEFAULT_MAX_AUTHOR_IMAGES, RefusedImages
from roomkit.channels._direct_publication import scope_direct_prompt
from roomkit.channels._discussion_turn import discussion_turn
from roomkit.channels._mark_copies import compile_mark_patterns
from roomkit.channels._served_execution import ServedExecutionGate
from roomkit.channels._served_tools import (
    CollisionLog,
    refuse_host_tools,
)
from roomkit.channels._server_instructions import server_instructions_block
from roomkit.channels._skill_activation import SkillActivationMemory
from roomkit.channels._strategy_turn import in_strategy_turn
from roomkit.channels._task_planner import TaskPlanner
from roomkit.channels._tool_eviction import ToolEviction
from roomkit.channels._tool_registry import ChannelRegistry, ToolOrigin
from roomkit.channels._tool_search import checked_threshold_tokens
from roomkit.channels._tool_search_constants import (
    DEFAULT_TOOL_SEARCH_THRESHOLD,
    DEFAULT_TOOL_SEARCH_THRESHOLD_PCT,
    DEFAULT_TOOL_SEARCH_THRESHOLD_TOKENS,
)
from roomkit.channels._tool_sources import host_tools
from roomkit.channels._tool_usage import ToolUsageMemory
from roomkit.channels._turn_budget import turn_budget
from roomkit.channels._turn_config import ConfigProvider
from roomkit.channels.base import Channel
from roomkit.core._authors import People
from roomkit.core._changes import opens_no_turn
from roomkit.memory.base import MemoryProvider
from roomkit.memory.sliding_window import SlidingWindowMemory
from roomkit.models.channel import (
    AI_CHANNEL_CONTEXT_EVENTS,
    ChannelBinding,
    ChannelCapabilities,
    ChannelDeclaration,
    ChannelOutput,
    RetryPolicy,
    ai_channel_capabilities,
)
from roomkit.models.context import RoomContext
from roomkit.models.delivery import InboundMessage
from roomkit.models.enums import (
    ChannelCategory,
    ChannelDirection,
    ChannelType,
    EventType,
)
from roomkit.models.event import RoomEvent, is_tool_call_record
from roomkit.observations import ObservationPolicy
from roomkit.providers.ai.base import (
    AIImagePart,
    AIProvider,
    AITextPart,
    AIThinkingPart,
    AITool,
    AIToolCallPart,
    AIToolResultPart,
)
from roomkit.providers.ai.json_schema import check_portable_schema
from roomkit.realtime.base import RealtimeBackend
from roomkit.tools._execution import ToolSchedule
from roomkit.tools._human_input_channel import ChannelHumanInput, warn_plain_handler
from roomkit.tools.compose import compose_tool_handlers
from roomkit.tools.concurrency import ToolConcurrency
from roomkit.tools.context import _current_loop_ctx, _ToolLoopContext
from roomkit.tools.policy import ToolPolicy
from roomkit.tools.repeat import ConsecutiveRounds, ToolRepeatPolicy
from roomkit.tools.timeout import ToolTimeouts

if TYPE_CHECKING:
    from roomkit.channels._ai_callbacks import AfterToolRoundHook
    from roomkit.models.tool_call import ContinuationPolicy, ToolCallCallback, ToolCallObserver
    from roomkit.providers.ai.base import AIContext
    from roomkit.sandbox.executor import SandboxExecutor
    from roomkit.skills.executor import ScriptExecutor
    from roomkit.skills.registry import SkillRegistry
    from roomkit.speaking.base import SpeakDecision, SpeakPolicy
    from roomkit.speaking.thinker import Thinker
    from roomkit.tools.base import Tool, ToolSource
    from roomkit.tools.external import ExternalToolHandler
    from roomkit.tools.human_input import HumanInputToolHandler

# A tool may answer with plain text or a content-part list (text + images,
# e.g. a screenshot) — providers without image support flatten via as_text().
ToolResult = str | list[AITextPart | AIImagePart]
ToolHandler = Callable[[str, dict[str, Any]], Awaitable[ToolResult]]
# What a handler returns is the tool's answer. To decline a call instead, raise
# ``roomkit.ToolRefusedError``; to say it ran and failed, ``roomkit.ToolFailedError``:
# the message reaches the model verbatim and the call is marked failed (refused, for
# the first), where a returned body would read as work that was done.


# What an AI channel's transcript says of an event whose content extracts to
# nothing (an upload without a caption, say): a text, or None to omit it.
EmptyEventDescriber = Callable[[RoomEvent], str | None]

# Content part union — matches AIMessage.content list type
_ContentPart = AITextPart | AIImagePart | AIToolCallPart | AIToolResultPart | AIThinkingPart

logger = logging.getLogger("roomkit.channels.ai")


def _portable_schema(schema: dict[str, Any] | None) -> dict[str, Any] | None:
    """*schema*, checked against the portable subset now: one outside it fails
    at construction rather than on the first message."""
    if schema is not None:
        check_portable_schema(schema)
    return schema


class AIChannel(
    AIThinkingMixin,
    AISpeakingMixin,
    AIStreamingMixin,
    AIGenerationMixin,
    AIToolsMixin,
    AIContextMixin,
    AIResilienceMixin,
    AIToolPolicyMixin,
    AISteeringMixin,
    AIEventsMixin,
    Channel,
):
    """AI intelligence channel that generates responses using an AI provider."""

    channel_type = ChannelType.AI
    category = ChannelCategory.INTELLIGENCE
    direction = ChannelDirection.BIDIRECTIONAL
    # Its turn reads the room through visible_events() itself (RFC §7.5 rule 8).
    _filters_own_context = True

    def __init__(
        self,
        channel_id: str,
        provider: AIProvider | None = None,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        max_context_events: int = AI_CHANNEL_CONTEXT_EVENTS,
        tool_handler: ToolHandler | None = None,
        tools: list[AITool | Tool | ToolSource] | None = None,
        max_tool_rounds: int = 50,
        tool_loop_timeout_seconds: float | None = 300.0,
        tool_loop_warn_after: int = 25,
        max_empty_retries: int = 1,
        continuation: ContinuationPolicy | None = None,
        thinking_coalesce_ms: float = 80.0,
        thinking_coalesce_chars: int = 256,
        retry_policy: RetryPolicy | None = None,
        router: AIRouter | None = None,
        skills: SkillRegistry | None = None,
        skills_in_prompt: bool = True,
        script_executor: ScriptExecutor | None = None,
        sandbox: SandboxExecutor | None = None,
        external_tool_handler: ExternalToolHandler | None = None,
        human_input_handler: HumanInputToolHandler | None = None,
        memory: MemoryProvider | None = None,
        tool_policy: ToolPolicy | None = None,
        thinking_budget: int | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        response_schema: dict[str, Any] | None = None,
        evict_threshold_tokens: int = 5000,
        enable_planning: bool = False,
        config_provider: ConfigProvider | None = None,
        tool_search: bool | None = None,
        tool_search_pinned: list[str] | None = None,
        tool_search_threshold: int = DEFAULT_TOOL_SEARCH_THRESHOLD,
        tool_search_threshold_pct: float = DEFAULT_TOOL_SEARCH_THRESHOLD_PCT,
        tool_search_miss_hint: str | None = None,
        turn_budget_tokens: int | None = None,
        turn_budget_usd: float | None = None,
        tool_search_threshold_tokens: int | None = DEFAULT_TOOL_SEARCH_THRESHOLD_TOKENS,
        tool_timeout_seconds: float | None = 30.0,
        tool_timeouts: Mapping[str, float | None] | None = None,
        describe_empty_event: EmptyEventDescriber | None = None,
        max_author_images: int | None = DEFAULT_MAX_AUTHOR_IMAGES,
        speak_policy: SpeakPolicy | None = None,
        speak_timeout: float = 2.0,
        thinker: Thinker | None = None,
        think_wait: float = 1.5,
        server_instructions: Mapping[str, str | None] | None = None,
        text_coalesce_ms: float = 80.0,
        text_coalesce_chars: int = 256,
        *,
        tool_concurrency: Mapping[str, ToolConcurrency] | None = None,
        tool_barriers: Mapping[str, Callable[[dict[str, Any]], bool]] | None = None,
        tool_repeat_policy: ToolRepeatPolicy | ConsecutiveRounds | None = None,
        early_tools: Collection[str] | None = None,
        observations: ObservationPolicy | None = None,
        tool_invalidation: Mapping[str, Collection[str]] | None = None,
        capability_prompt: str | None = None,
        replay_stored_tool_images: bool = False,
        publish_thinking_text: bool = False,
        publish_tool_call_text: bool = False,
        publish_text_deltas: bool = False,
        serialize_room_turns: bool = False,
        steer_room_turns: bool = False,
        tool_call_intents: bool = False,
        tool_call_intents_required: bool = False,
        tool_call_intents_only: list[str] | None = None,
    ) -> None:
        super().__init__(channel_id)
        # Whether the agent speaks on an event (RFC §6.4): none, it answers every one.
        self._store_speak_policy(speak_policy, speak_timeout)
        # What it thinks while it listens (RFC §6.4): none, no thought.
        self._store_thinker(thinker, think_wait, speak_policy)
        self._store_provider(provider, router)
        self._store_turn_budget(turn_budget_tokens, turn_budget_usd, provider)
        self._capability_prompt = capability_prompt
        self._store_prompt_sources(system_prompt, skills, skills_in_prompt, server_instructions)
        # Per-turn config resolution — see channels/_turn_config.py. When
        # set, system prompt / tools / sampling are resolved fresh at the
        # start of every turn instead of living as attach-time snapshots.
        self._config_provider = config_provider
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._replay_stored_tool_images = replay_stored_tool_images
        self._store_transcript_rules(
            max_context_events, memory, describe_empty_event, max_author_images
        )
        self._thinking_budget = thinking_budget
        self._enable_thinking = enable_thinking
        self._reasoning_effort = reasoning_effort
        # Every turn's answer is constrained to this schema unless the binding
        # or the config provider says otherwise (RFC §6.7).
        self._response_schema = _portable_schema(response_schema)
        self._store_loop_rules(
            max_tool_rounds, tool_loop_warn_after, max_empty_retries, continuation
        )
        self._store_tool_bounds(tool_loop_timeout_seconds, tool_timeout_seconds, tool_timeouts)
        self._observations = observations
        if observations and early_tools:
            early_tools = set(early_tools).difference(observations.invalidate_after)
        self._tool_schedule = ToolSchedule(
            tool_concurrency, tool_invalidation, early_tools, tool_barriers
        )
        if tool_repeat_policy is None:
            tool_repeat_policy = ToolRepeatPolicy.PER_CALL
        self._tool_repeat_policy = (
            tool_repeat_policy
            if isinstance(tool_repeat_policy, ConsecutiveRounds)
            else ToolRepeatPolicy(tool_repeat_policy)
        )
        # Reasoning-stream coalescing window — see _ThinkingCoalescer. Per-token
        # thinking deltas are batched into one realtime publish per window so a
        # long reasoning trace costs 10-100x fewer ephemeral events + WS sends
        # while staying visibly real-time. 0 ms disables (publish every delta).
        self._thinking_coalesce_ms = thinking_coalesce_ms
        self._thinking_coalesce_chars = thinking_coalesce_chars
        # The reasoning repeats what the model read, and a room's realtime
        # channel has no visibility gate: its text goes to the subscribers only
        # when the host asks. Its length and its round always do.
        self._publish_thinking_text = publish_thinking_text
        # A call's arguments and its result's preview, the same way: what a
        # BEFORE_BROADCAST hook blocks or redacts on the call's rows would
        # reach a subscriber in clear, so they go only when the host asks.
        # Each call's id, tool, status and intent always do (RFC §8.4).
        self._publish_tool_call_text = publish_tool_call_text
        # The answer's text as it is written, the same way: one TEXT_DELTA per
        # window, for the code that delegated a task (RFC §6.4). Off unless
        # the host asks, and published by the room's owner only for a turn a
        # delegation reads as its trace: BEFORE_BROADCAST does not see this
        # stream, so no turn it judges has its text published (RFC §23.3).
        self._publish_text_deltas = publish_text_deltas
        # A room's turns one after the other, each reading the answers before
        # it (RFC §6.4); with steering, a message that comes while a turn runs
        # is read by that turn instead (§21.3).
        self._serialize_room_turns = serialize_room_turns or steer_room_turns
        self._steer_room_turns = steer_room_turns
        self._text_coalesce_ms = text_coalesce_ms
        self._text_coalesce_chars = text_coalesce_chars
        self._retry_policy = retry_policy
        self._script_executor = script_executor
        self._sandbox = sandbox
        self._tool_policy = tool_policy
        self._eviction = ToolEviction(threshold_tokens=evict_threshold_tokens)
        # Per-conversation record of tools the agent has called: re-reveals
        # used tools each turn so a tool used once stays callable under Tool
        # Search, and replays the latest images they returned. See _tool_usage.
        self._tool_usage = ToolUsageMemory(recorded=self._in_tool_memory)
        # Per-conversation record of the skills the model activated. Their bodies
        # ride the system prompt from the next turn on, so ``activate_skill``
        # answers with a short ACK instead of re-sending a multi-KB body every
        # turn (the rebuilt context drops tool results). See _skill_activation.
        self._skill_activation = SkillActivationMemory()
        # The host's approvals of code run while a served skill is active.
        self._served_execution = ServedExecutionGate()
        self._planner = TaskPlanner() if enable_planning else None
        # Tool Search: ``None`` auto-enables it when the deferrable schemas
        # pass ``tool_search_threshold_tokens`` (cost, whatever the window) or
        # ``tool_search_threshold_pct`` % of the window (fit); with the window
        # unknown, past the ``tool_search_threshold`` tool count. True/False
        # force it. The text loop re-sends its tool list every round, so a
        # reveal is a per-round re-filter, unlike the realtime channel's
        # provider.reconfigure. See ``should_activate_tool_search``.
        self._tool_search = tool_search
        self._tool_search_pinned: set[str] = set(tool_search_pinned or [])
        self._tool_search_threshold = tool_search_threshold
        self._tool_search_threshold_pct = tool_search_threshold_pct
        self._tool_search_threshold_tokens = checked_threshold_tokens(tool_search_threshold_tokens)
        self._tool_search_miss_hint = tool_search_miss_hint

        self._init_tool_surface(
            tool_handler,
            tools,
            human_input_handler,
            tool_call_intents,
            tool_call_intents_required,
            tool_call_intents_only,
        )

        # Active tool loops for steering (loop_id -> context)
        self._active_loops: dict[str, _ToolLoopContext] = {}

        self._init_framework_callbacks()
        # External tool handler for provider-executed tools (e.g. Claude Code)
        self._external_tool_handler = external_tool_handler

    def _store_prompt_sources(
        self,
        system_prompt: str | None,
        skills: SkillRegistry | None,
        skills_in_prompt: bool,
        server_instructions: Mapping[str, str | None] | None,
    ) -> None:
        """Keep what the turn's system prompt is built from, besides the
        channel's tools: the host's prompt, the skills and the instructions of
        the MCP servers the host names, by its label for each (RFC §21.2).

        The servers' instructions are rendered here, once: a label that is not
        an identifier raises ``ValueError``, and a server's text past
        :data:`~roomkit.channels._server_instructions.MAX_SERVER_INSTRUCTIONS_CHARS`
        is cut with a warning.
        """
        self._system_prompt = system_prompt
        self._server_instructions = server_instructions_block(server_instructions)
        self._skills = skills
        # Hosts that render their own skills manifest inside ``system_prompt``
        # (e.g. positioned above a prompt-cache boundary) set this to False to
        # skip the automatic preamble+XML injection while keeping the skill
        # activation tools.
        self._skills_in_prompt = skills_in_prompt

    def _store_provider(self, provider: AIProvider | None, router: AIRouter | None) -> None:
        """Keep what serves the channel's turns: one *provider*, or a *router*
        that picks one per turn (RFC §6.4). One of the two, never both."""
        if (provider is None) == (router is None):
            raise ValueError("AIChannel takes a provider or a router, one of the two")
        self._provider = provider
        self._router = router

    def _store_turn_budget(
        self, tokens: int | None, usd: float | None, provider: AIProvider | None
    ) -> None:
        """Keep the channel's default turn budget, which the binding and the
        config provider may override per turn; a budget that is not a positive
        number, or a cost budget for an unpriced model, fails here (RFC §6.4).
        With a router, the price is checked per turn, on the model it picks."""
        turn_budget(tokens, usd, provider)
        self._turn_budget_tokens = tokens
        self._turn_budget_usd = usd

    def _store_transcript_rules(
        self,
        max_events: int,
        memory: MemoryProvider | None,
        describe_empty_event: EmptyEventDescriber | None,
        max_author_images: int | None,
    ) -> None:
        """Keep how a turn's transcript is built: the history it reads (the
        channel's memory, a sliding window of *max_events* by default), what
        it says of an event whose content extracts to nothing, and how many
        of the images its authors sent go as images (RFC §6.4; None, all)."""
        if max_author_images is not None and max_author_images < 0:
            raise ValueError(f"max_author_images must be >= 0, got {max_author_images}")
        self._max_context_events = max_events
        self._memory = memory or SlidingWindowMemory(max_events=max_events)
        self._describe_empty_event = describe_empty_event
        self._max_author_images = max_author_images
        # The images a provider refused, per room: sent as a mention after.
        self._refused_images = RefusedImages()

    def _store_loop_rules(
        self,
        max_rounds: int,
        warn_after: int,
        max_empty_retries: int,
        continuation: ContinuationPolicy | None,
    ) -> None:
        """Keep the rules the tool loop applies between rounds: its round cap,
        when it warns, and the tries an empty round and the continuation policy
        share, the policy going on an answer that did not act (RFC §6.4)."""
        self._max_tool_rounds = max_rounds
        self._tool_loop_warn_after = warn_after
        self._max_empty_retries = max_empty_retries
        self._continuation = continuation

    def _store_tool_bounds(
        self,
        loop_seconds: float | None,
        call_seconds: float | None,
        per_tool: Mapping[str, float | None] | None,
    ) -> None:
        """Keep the turn's tool-loop deadline and each call's own bound (RFC §21.6).

        The deadline is read between rounds, so it cannot stop a handler that
        never answers: the call bound does, costing the call rather than the
        turn. A bound that is not positive fails here.
        """
        self._tool_loop_timeout_seconds = loop_seconds
        self._tool_timeouts = ToolTimeouts(call_seconds, dict(per_tool or {}))

    def _init_tool_surface(
        self,
        tool_handler: ToolHandler | None,
        tools: list[AITool | Tool | ToolSource] | None,
        human_input_handler: HumanInputToolHandler | None,
        tool_call_intents: bool,
        tool_call_intents_required: bool,
        tool_call_intents_only: list[str] | None,
    ) -> None:
        """The tools this channel declares and the handlers that serve them."""
        # Whether its model writes each call's intent, for the person, in a
        # property its tools' schemas are shown with (RFC §6.4), and whether
        # those schemas list it as required: a call without one still runs.
        # With a list of names, only those tools ask for it; None asks all.
        self._tool_call_intents = tool_call_intents
        self._tool_call_intents_required = tool_call_intents_required
        self._tool_call_intents_only = (
            None if tool_call_intents_only is None else frozenset(tool_call_intents_only)
        )
        # The person's tools, which the channel serves itself, before the
        # host's handler, under their own timeout (RFC §9.3, §21.6).
        self._human_input = ChannelHumanInput(human_input_handler, self.channel_type)
        warn_plain_handler(tool_handler, self.channel_id)
        extracted_defs, effective_handler = self._compose_host_tools(tool_handler, tools)

        # The host's handler, kept apart: all dispatch goes through
        # _channel_tool_handler, which routes to the registry's entries (the
        # channel's own tools, orchestration's), the sandbox, the person's
        # tools, then to this.
        self._user_tool_handler = effective_handler

        # The host's tools (from the constructor), served by its handler.
        self._user_tools: list[AITool] = extracted_defs
        # What the channel serves itself and what orchestration sets up on it,
        # each tool with its traits, for every room or one (RFC §19.7, §21.1).
        self._registry = ChannelRegistry(
            self.channel_id, self._host_tool_names, self._turn_search_tools
        )
        self._register_channel_tools()

        # Host tools that collide with the channel's own (RFC §21.1), each
        # reported once.
        self._collisions = CollisionLog(self.channel_id)
        names = (tool.name for tool in self._user_tools)
        refuse_host_tools(names, self._channel_tool_names(), self.channel_id)
        self._human_input.refuse_collisions(self._channel_own_names(), self.channel_id)

    def _compose_host_tools(
        self,
        tool_handler: ToolHandler | None,
        tools: list[AITool | Tool | ToolSource] | None,
    ) -> tuple[list[AITool], ToolHandler | None]:
        """The host's tool definitions, and the one handler that serves them:
        its own, then the handlers of its Tool objects. The tool sources are
        kept for each turn to read, each serving the names the turn declares
        from it (RFC §21.2)."""
        self._host_tools, extracted_handler = host_tools(tools, self.channel_id)
        extracted_defs = self._host_tools.definitions

        # Merge explicit tool_handler with handlers extracted from Tool objects
        effective_handler = tool_handler
        if extracted_handler and tool_handler:
            effective_handler = compose_tool_handlers(tool_handler, extracted_handler)
        elif extracted_handler:
            effective_handler = extracted_handler
        return extracted_defs, effective_handler

    def _host_tool_names(self) -> list[str]:
        """The names the host's own tools carry: its definitions and its
        human-input tools, served by the handlers it gave."""
        names = [tool.name for tool in self._user_tools]
        names.extend(self._human_input.declared_names)
        return names

    def _ends_turn(self, name: str, room_id: str | None) -> bool:
        """Whether a served call to *name* in *room_id* ends the turn: a
        delegation's result tool (RFC §23.3)."""
        traits = self._registry.traits(name, room_id)
        return traits is not None and traits.ends_turn

    def _in_tool_memory(self, name: str) -> bool:
        """Whether a call to *name* is work the agent did, which later turns
        replay: not a discovery or housekeeping tool of the channel's own."""
        traits = self._registry.traits(name)
        return traits is None or traits.in_tool_memory

    def _init_framework_callbacks(self) -> None:
        """The callbacks the framework injects on ``register_channel``, unset until then."""
        # Realtime backend for ephemeral tool call events
        self._realtime: RealtimeBackend | None = None
        # Unified tool call hook callback
        self._tool_call_hook: ToolCallCallback | None = None
        # Fired for a call that failed or was refused — observers only.
        self._tool_observer_hook: ToolCallObserver | None = None
        # Fired for a call a provider already ran — a report, nothing applied.
        self._tool_report_hook: ToolCallObserver | None = None
        self._before_tool_call_hook = None
        self._after_response_hook = None
        self._before_generation_hook = None
        # AFTER_TOOL_ROUND, between two rounds of the tool loop (RFC §6.4).
        self._after_tool_round_hook: AfterToolRoundHook | None = None
        self._thinking_hook = None
        self._plan_updated_hook = None
        # Tool-usage hydration loader: fetches this channel's persisted tool
        # rows in a room so ToolUsageMemory survives channel-object lifetimes
        # (restarts, cache expiry) — the in-memory store dies with the object
        # while conversations outlive it.
        self._tool_usage_loader = None
        # The reader of this channel's stored tool rows in a room, for the
        # turn's history: wired at registration.
        self._tool_history_loader = None
        # The room's background tasks for the turn's notes (RFC §23.4), read
        # from the framework's StatusBus: wired at registration.
        self._room_tasks_loader = None
        # What the room's cameras last saw, for the turn's notes (RFC §12.8.7):
        # wired at registration.
        self._room_vision_loader = None
        # The application's resolver of the media its references name
        # (RFC §6.4): wired at registration from the framework's.
        self._media_resolver = None
        # The application's reader of the media an event carries beside its
        # content (RFC §6.4): wired at registration from the framework's.
        self._attached_media = None

    @property
    def tool_handler(self) -> ToolHandler | None:
        """The host's tool handler: it serves every tool neither the channel,
        a tool source nor orchestration serves (RFC §21.1, §21.2).

        Replacing it replaces the host's handler only: the channel's own tools
        and the ones orchestration set up keep being served. It is the
        channel's in every room the channel serves: a handler that keeps state
        keys it by the turn's room (``current_tool_room_id()``).
        """
        return self._user_tool_handler

    @tool_handler.setter
    def tool_handler(self, value: ToolHandler | None) -> None:
        self._user_tool_handler = value

    @property
    def provider(self) -> AIProvider | None:
        """The provider the channel was given; ``None`` with a router, which
        picks one per turn. The provider that served an answer is on its
        message, as ``ai_provider`` and ``ai_model`` (RFC §6.4)."""
        return self._provider

    @property
    def router(self) -> AIRouter | None:
        """The router that picks each turn's provider, if the channel has one."""
        return self._router

    @property
    def provider_name(self) -> str | None:
        """The provider's name, or the router's label with a router."""
        if self._router is not None:
            return self._router.name
        return super().provider_name

    def _turn_provider(self) -> AIProvider:
        """The provider the running turn is on (RFC §6.4): the one the router
        picked at its start or handed a retry to, else the channel's own."""
        loop_ctx = _current_loop_ctx.get()
        if loop_ctx is not None and self._routed(loop_ctx):
            assert loop_ctx.provider is not None  # what _routed checked
            return loop_ctx.provider
        if self._provider is None:
            raise RuntimeError(f"AIChannel {self.channel_id!r}: no turn is routed here")
        return self._provider

    def _turn_started_on(self) -> AIProvider:
        """The provider the running turn started on (RFC §6.4): the one the
        router picked at its start, else the channel's own. Whether the turn
        holds tools unseen is its, whichever provider serves a later round."""
        loop_ctx = _current_loop_ctx.get()
        if loop_ctx is not None and self._routed(loop_ctx) and loop_ctx.started_on is not None:
            return loop_ctx.started_on
        return self._turn_provider()

    def _routed(self, loop_ctx: _ToolLoopContext) -> bool:
        """Whether *loop_ctx* holds a provider this channel's turn runs on."""
        return loop_ctx.provider is not None and loop_ctx.provider_of == self.channel_id

    async def _route_turn(self, loop_ctx: _ToolLoopContext, request: RouteRequest) -> AIProvider:
        """Set the turn's provider on *loop_ctx*: the channel's own, or the
        one its router picks for *request* (RFC §6.4), told the channel's
        telemetry."""
        loop_ctx.route_request = request
        if self._router is None:
            provider = self._provider
            assert provider is not None  # one of the two, checked at construction
        else:
            provider = await self._router.route(request)
            if provider is None:
                raise ValueError(f"router {self._router.name!r} named no provider for a turn")
            self._telemetry_to(provider)
        loop_ctx.provider = loop_ctx.started_on = provider
        loop_ctx.provider_of = self.channel_id
        return provider

    @property
    def system_prompt(self) -> str | None:
        """The system prompt used to build request context each turn."""
        return self._system_prompt

    def set_system_prompt(self, prompt: str | None) -> None:
        """Replace the system prompt for subsequent turns.

        ``AIChannel`` rebuilds its request context from ``self._system_prompt``
        at the start of every turn, so the new prompt takes effect on the next
        turn with no reconnect and no loss of memory or tool state — the
        supported way to swap personas/attitudes mid-conversation.

        The prompt is the channel's, in every room it serves (an executor runs
        one build in all its agent's rooms): a prompt carrying one room's
        details reaches the other rooms' turns. What differs per room comes
        with that room's turn, through a ``config_provider``.

        Note: when a ``config_provider`` is set the system prompt is resolved
        fresh per turn, so this value is overridden on the next turn.
        """
        self._system_prompt = prompt

    @property
    def extra_tools(self) -> list[AITool]:
        """The host's tools given as definitions. The tools orchestration sets
        up for the channel are its room owner's, which lists them in each turn
        (RFC §10.6.5); a tool source's are read at the start of each turn
        (RFC §21.2), so none of them is here."""
        return list(self._user_tools)

    def active_skill_names(self, room_id: str | None) -> set[str]:
        """Skills whose instructions are binding in *room_id* right now.

        Runtime state, not the catalogue: these are the activations recorded for
        this conversation, which is exactly what the system prompt already
        carries under "Active skill instructions". A host rendering its own
        manifest (``skills_in_prompt=False``) cannot otherwise tell an available
        skill from an active one, and pushing the model to load what is already
        binding costs a tool round and contradicts the rules in front of it.
        """
        return self._skill_activation.active_names(room_id)

    def _propagate_telemetry(self) -> None:
        """Propagate telemetry to AI provider."""
        if self._provider is not None:
            self._telemetry_to(self._provider)

    def _telemetry_to(self, provider: AIProvider) -> None:
        """Hand *provider* the channel's telemetry, once the kit set one."""
        telemetry = getattr(self, "_telemetry", None)
        if telemetry is not None:
            provider._telemetry = telemetry

    @property
    def info(self) -> dict[str, Any]:
        serves = self._router if self._router is not None else self._provider
        return {"provider": type(serves).__name__, "active_turns": self.active_turns}

    @property
    def active_turns(self) -> int:
        """Turns being produced right now.

        Every turn's tool loop registers itself in ``_active_loops`` for
        steering, from the start of its generation to its ``finally``. The
        span starts when the turn is *consumed*: a streaming output handed
        back by ``on_event`` and not yet iterated reads 0, a window the
        caller's own wait has to cover. ``close()`` cuts whichever turn is
        running, so a caller retiring this object waits for zero first.
        """
        return len(self._active_loops)

    def capabilities(self) -> ChannelCapabilities:
        """Text, rich content and media whatever the model sees: the channel
        reads each media itself, an image for a model that sees, its label or
        the host's description otherwise, so the event a turn answers reads as
        the same event does in its history (RFC §6.4)."""
        return ai_channel_capabilities()

    async def handle_inbound(self, message: InboundMessage, context: RoomContext) -> RoomEvent:
        raise NotImplementedError("AI channel does not accept inbound messages")

    @scope_direct_prompt
    async def on_event(
        self, event: RoomEvent, binding: ChannelBinding, context: RoomContext
    ) -> ChannelOutput:
        """React to an event: the channel answers, as its speak policy decides.

        Only a message or an instruction opens a turn, a strategy's
        included (RFC §6.4): a notice, a reaction or a participant's arrival
        goes to the memory, not answered, and an edit or a delete is no
        message a turn may answer (RFC §10.3); the next message is answered
        in the room they left.

        A strategy that takes the agent's turns in a room (a loop, a
        supervisor's delegation passes) runs on the room's owner and asks each
        generation as a strategy turn, which the channel answers past its
        speak policy and its thinker (RFC §10.6.1).
        """
        if opens_no_turn(event):
            return await self._read_without_turn(event, context)
        if in_strategy_turn():
            return await self._respond(event, binding, context)
        room_id = context.room.id if context.room else event.room_id
        decision = await self._speak_decision(event, context, self._thought_of(room_id))
        if decision is None or decision.mode != "silent":
            notes = await self._speaking_notes(room_id, decision)
            return await self._respond(event, binding, context, notes=notes)
        # No turn, but the conversation is the agent's memory all the same;
        # a discussion handed it already when it committed (RFC §19.7.5 rule 3).
        if discussion_turn(event) is None:
            await self._ingest_event(event, context)
        decision = await self._think_while_listening(event, binding, context, decision)
        if decision.mode == "silent":
            return ChannelOutput.empty()
        notes = await self._speaking_notes(room_id, decision)
        return await self._respond(event, binding, context, notes=notes, ingested=True)

    async def _read_without_turn(self, event: RoomEvent, context: RoomContext) -> ChannelOutput:
        """No turn on an event that is no message nor instruction (RFC §6.4),
        nor on an edit or a delete, which step 8a applied (RFC §10.3). The
        memory learns it as it learns every event the channel is handed, but
        the channel's own and a tool call's record."""
        own = event.source.channel_id == self.channel_id
        if not own and not is_tool_call_record(event) and discussion_turn(event) is None:
            await self._ingest_event(event, context)
        return ChannelOutput.empty()

    async def _speaking_notes(
        self, room_id: str, decision: SpeakDecision | None
    ) -> tuple[str, ...]:
        """What a decided turn's notes carry: the agent's thought, then what the
        decision asks (RFC §6.4)."""
        if decision is None:
            return ()
        return (*await self._thought_notes(room_id), *speak_notes(decision))

    async def on_room_attached(self, room_id: str, binding: ChannelBinding) -> None:
        """A room the channel joins starts from an empty thought, and open to the
        agent, whatever an earlier room of the same id left (RFC §6.4). The
        patterns that find a copy of a runtime mark are compiled now, off the
        event loop, rather than by the first turn: the compilation takes most
        of a second, and a voice agent's first answer would wait for it."""
        await compile_mark_patterns()
        await self._forget_room(room_id)

    async def on_room_detached(self, room_id: str) -> None:
        """Everything the channel keeps for the room goes with the binding, or
        when a turn elsewhere made it stale (RFC §6.4, §10.6.2): its thought,
        what the speak policy kept, its plan, the images its provider
        refused, its records of tools used and skills activated, which its
        next turn hydrates again from the store, the tool results it stored
        and the approvals to run a served skill's code given there."""
        await self._forget_room(room_id)

    async def _forget_room(self, room_id: str) -> None:
        await self._forget_thought(room_id)
        if self._speak_policy is not None:
            self._speak_policy.forget_room(room_id)
        if self._planner is not None:
            self._planner.forget(room_id)
        self._refused_images.forget(room_id)
        self._tool_usage.forget(room_id)
        self._skill_activation.forget(room_id)
        self._eviction.forget(room_id)
        self._served_execution.forget(room_id)

    async def _thinking_context(
        self, event: RoomEvent, binding: ChannelBinding, context: RoomContext
    ) -> AIContext | None:
        """What the thinker reads on *event*: its context, built as for an answer
        and passed through BEFORE_AI_GENERATION as a thought (RFC §6.4), which a
        hook may change; ``None`` when a hook blocks it."""
        loop_ctx = self._turn_loop_ctx(event, context)
        loop_ctx.names_every_speaker = True  # the thinker knows who speaks (§6.4)
        token = _current_loop_ctx.set(loop_ctx)
        try:
            ai_context = await self._build_context(event, binding, context)
            ai_context, blocked = await self._fire_before_generation_hook(
                ai_context, event, purpose="thought"
            )
        finally:
            loop_ctx.running = False
            _current_loop_ctx.reset(token)
        return None if blocked else ai_context

    @property
    def thinks_while_listening(self) -> bool:
        """Whether the channel carries a thinker (RFC §6.4), which a
        discussion refuses (RFC §19.7.5)."""
        return self._thinker is not None

    def declaration(self) -> ChannelDeclaration:
        return (
            super()
            .declaration()
            .model_copy(
                update={
                    "thinks_while_listening": self.thinks_while_listening,
                    "takes_owner_tools": True,
                }
            )
        )

    async def _respond(
        self,
        event: RoomEvent,
        binding: ChannelBinding,
        context: RoomContext,
        *,
        notes: tuple[str, ...] = (),
        ingested: bool = False,
    ) -> ChannelOutput:
        """Answer an event with this channel's own turn.

        Skips events from this channel to prevent self-loops. Every other
        message or instruction runs the one tool loop (RFC §6.4): it yields text deltas round
        by round and executes tool calls between rounds, whatever the provider
        streams (one that does not is read through its ``generate()``) and
        whether the turn carries tools (a turn without any is one round).
        *notes* join the turn's notes: what a speak policy's decision asks.
        *ingested*: the memory provider already has the event.
        """
        if event.source.channel_id == self.channel_id:
            return ChannelOutput.empty()

        # A discussion handed the event to memory when it committed (RFC
        # §19.7.5 rule 3): its turn does not hand it again.
        if not ingested and discussion_turn(event) is None:
            await self._ingest_event(event, context)

        loop_ctx = self._turn_loop_ctx(event, context)
        token = _current_loop_ctx.set(loop_ctx)
        try:
            return await self._start_streaming_tool_response(event, binding, context, notes=notes)
        finally:
            # The stream, read later, runs a loop context of its own.
            loop_ctx.running = False
            _current_loop_ctx.reset(token)

    async def on_room_event(self, room_id: str, event: RoomEvent) -> None:
        """A committed event of *room_id* for the memory, a discussion's
        (RFC §19.7.5 rule 3), wherever the channel runs."""
        await self._ingest(room_id, event)

    async def _ingest_event(self, event: RoomEvent, context: RoomContext) -> None:
        """Hand *event* to the memory provider, read in its room."""
        await self._ingest(context.room.id if context.room else event.room_id, event)

    async def _ingest(self, room_id: str | None, event: RoomEvent) -> None:
        """Hand *event* to the memory provider (a stateful one, a vector store,
        indexes content as it arrives), whether the agent answers it or not.

        An instruction is the application's, not the conversation's (RFC
        §10.1.1): a memory provider never learns it as something said.
        """
        if not room_id or event.type == EventType.INSTRUCTION:
            return
        try:
            await self._memory.ingest(room_id, event, channel_id=self.channel_id)
        except Exception:
            logger.warning("Memory ingestion failed", exc_info=True)

    def _turn_loop_ctx(self, event: RoomEvent, context: RoomContext) -> _ToolLoopContext:
        """The per-turn context the turn's tool handlers read (RFC §21.4).

        Set on a per-invocation _ToolLoopContext visible via contextvar so that
        _build_context and the tool loop methods can read the participant's
        role (role-based tool policy). ``room_id`` rides the same contextvar:
        the channel object is registered once per channel_id and shared by
        every room it serves, so per-call room resolution
        (``current_tool_room_id``) is the only safe way for tool handlers to
        learn the originating room. The chain depth is the one this turn's
        response carries (RFC §8.3).
        """
        ctx = _ToolLoopContext()
        ctx.current_participant_role = self._resolve_participant_role(event, context)
        # A participant reached through other channels only is not the
        # sender, and their id read back would name them (RFC §5.5).
        people = People(context.participants)
        ctx.actor_id = None if people.names_another(event) else event.source.participant_id
        ctx.chain_depth = event.chain_depth + 1
        ctx.room_id = context.room.id if context.room else event.room_id
        ctx.room = context.room
        return ctx

    def _orchestration_tools(self, room_id: str | None) -> list[AITool]:
        """The tools orchestration set up for every room and for *room_id*
        (RFC §19.7), declared in *room_id*'s turns."""
        entries = self._registry.entries(room_id, source=ToolOrigin.ORCHESTRATION)
        return [entry.definition for entry in entries]

    def _orchestration_tool_names(self, room_id: str | None) -> set[str]:
        """The tools declared at every round of *room_id*'s turns, outside the
        catalogue Tool Search measures (RFC §21.1)."""
        return self._registry.names(room_id, lambda traits: traits.always_declared)

    async def deliver(
        self, event: RoomEvent, binding: ChannelBinding, context: RoomContext
    ) -> ChannelOutput:
        """Intelligence channels are not called via deliver by the router."""
        return ChannelOutput.empty()

    @property
    def recent_events_window(self) -> int:
        """Recent-events need = this channel's memory provider's window."""
        return self._memory.recent_events_window

    @property
    def serializes_room_turns(self) -> bool:
        """Whether its turns in a room run one after the other
        (``serialize_room_turns``, or whether it steers them, a subclass's
        ``steers_room_turns`` included)."""
        return self._serialize_room_turns or self.steers_room_turns

    @property
    def steers_room_turns(self) -> bool:
        """Whether a message that comes while its turn runs in the room is
        read by that turn (``steer_room_turns``)."""
        return self._steer_room_turns

    async def close(self) -> None:
        """Close the channel: its running turns first (their calls cancelled
        and reported, RFC §9.3), then its memory and executors.

        The provider or the router it was handed stays open: it is its
        owner's, who may share it with other channels, and closes it once
        nothing uses it (RFC §6.4)."""
        await self._end_running_turns()
        await self._close_minds()
        await self._human_input.close(self.channel_id)
        await self._memory.close()
        if self._script_executor is not None:
            await self._script_executor.close()
        if self._sandbox is not None:
            await self._sandbox.close()
