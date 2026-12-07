"""Streaming protocol markers for structured AI response segments.

These markers are yielded by AI streaming generators alongside ``str`` text
deltas. The framework's streaming consumer uses them to persist text segments
and tool call events at each boundary, rather than concatenating everything
into a single event.

Channels see the full mixed stream and choose what to render. Text-only
channels filter on ``isinstance(chunk, str)`` and skip the markers; richer
channels (CLI, web) can render tool calls and thinking inline.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from roomkit.models.enums import ToolCallOutcome


@dataclass(slots=True)
class InstructionReadMarker:
    """Yielded first by a turn the application's instruction opened, with the
    instruction's text as the turn read it (RFC §10.1.1).

    The framework stores it as the channel's own ``INSTRUCTION_READ`` row,
    visible to that channel alone, which its later turns replay where the
    turn read it. No reader of the stream is handed it.
    """

    text: str
    runtime_record: str | None = None
    """The instruction's provenance when the runtime wrote it (a background
    result handed back, RFC §6.4): its row carries it, and its later turns
    replay it with the runtime's marks kept."""


@dataclass(slots=True)
class ToolCallStartMarker:
    """Yielded when a tool call begins execution.

    One marker per individual tool call. Multiple markers may be yielded
    in sequence when tools execute in parallel within the same round.
    """

    tool_name: str
    tool_id: str
    arguments: dict[str, Any] = field(default_factory=dict)
    ran_with: dict[str, Any] | None = None
    """The arguments the call runs with once its gate fixed them (a
    ``BEFORE_TOOL_USE`` rewrite), set while it runs: a call the turn cuts is
    closed with them, as its report is (RFC §9.3)."""
    intent: str | None = None
    """What the call does, for the person (see ToolCallContent.intent)."""
    ended: ToolCallEndMarker | None = field(default=None, compare=False, repr=False)
    """The call's end, set as soon as it finished: a turn cut before its end
    marker went out closes it with this outcome, not as cancelled."""


@dataclass(slots=True)
class ToolCallEndMarker:
    """Yielded when a tool call completes.

    One marker per individual tool call, closing a prior
    :class:`ToolCallStartMarker`: the one whose ``ended`` it is, else the
    earliest still open under its ``tool_id`` (two calls under one id are
    two calls, RFC §12.4).
    """

    tool_name: str
    tool_id: str
    arguments: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    status: Literal["completed", "failed"] = "completed"
    duration_ms: int = 0
    error: str | None = None
    # MCP structuredContent captured before result eviction (see AIToolResultPart).
    structured_content: dict[str, Any] | None = None
    # How the call ended (see ToolCallContent.outcome).
    outcome: ToolCallOutcome | None = None
    # It ran although RoomKit refused it (see ToolCallContent.refused_but_ran).
    refused_but_ran: bool = False
    # What the call does, for the person (see ToolCallContent.intent).
    intent: str | None = None
    # The held tools its result made callable (see ToolCallContent.references).
    references: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ThinkingDeltaMarker:
    """Yielded for each chunk of the model's reasoning text.

    One marker per provider ``StreamThinkingDelta`` event, so reasoning
    arrives token-by-token in arrival order with the text deltas — no
    buffering, no race against an out-of-band channel. Channels that
    want to render reasoning inline handle this marker; others ignore it.
    """

    thinking: str


@dataclass(slots=True)
class UsageMarker:
    """Yielded after each generation of a turn: what it used, and what it ran on.

    In its order among the text and the rows, as :class:`ThinkingDeltaMarker`,
    so a channel can show what a long turn uses as it goes. ``usage`` is that
    generation's alone, empty when it reported no counters; ``model`` and
    ``provider`` name what served it, a fallback provider when it did. The
    store holds none of it.

    A generation whose provider tells its input as its stream starts yields
    it first, ``partial``: what the generation used so far, which the marker
    after it replaces. A channel that sums usage skips a partial marker. A
    generation in flight has told only that: the record of a turn cut there
    holds what the generations before it told, and what it told (RFC §6.4).
    A channel that does not show usage ignores it.
    """

    usage: dict[str, Any] = field(default_factory=dict)
    model: str | None = None
    provider: str | None = None
    partial: bool = False


@dataclass(slots=True)
class SegmentBreakMarker:
    """Yielded when the loop goes on after a round that ended without a call.

    The round's text, if any, is a segment of its own, as text before a call
    is: a continuation the channel's policy asked for, or another try at a
    round with nothing to deliver. A consumer ends the segment it holds there,
    so the next round's text never runs on from it (RFC §6.4). One that only
    renders text ignores it.
    """


#: Why a tool loop stopped. ``completed`` is the model having answered; every
#: other value is the loop ending on a rule of its own.
#:
#: ``force_stopped`` is the anti-loop ripcord: the model kept re-issuing a call
#: the guard had already blocked, so one last generation was told to answer
#: from what it had, and none of its calls runs. It usually produces text,
#: which is exactly why it needs its own name — that text is a summary of a
#: turn the platform cut short, not an answer, and a caller that reads
#: ``completed`` delivers it as one.
#:
#: ``budget_exceeded`` is a turn that reached its token or cost budget at a
#: round boundary: the calls its last generation asked for do not run, and no
#: further generation is asked for (RFC §6.4).
#:
#: ``unfinished`` is an answer the channel's continuation policy still asked
#: to go on once the tries it shares with an empty round had run out: its text
#: announced an action the model never took (RFC §6.4).
#:
#: ``error`` is a turn the provider interrupted after a tool round: the rounds
#: are kept, each round's text as its own message, and it is an error too
#: (ON_ERROR fires, the caller reads it on ``InboundResult.error``). The loop
#: yields its ``LoopEndMarker``, then the exception reaches the consumer.
#: RFC §6.4.
LoopEndReason = Literal[
    "completed",
    "max_rounds",
    "timeout",
    "budget_exceeded",
    "truncated",
    "empty_response",
    "unfinished",
    "force_stopped",
    "cancelled",
    "error",
]


@dataclass(slots=True)
class LoopEndMarker:
    """Yielded once as an AI channel's streamed response ends, saying why.

    The tool loop knows exactly which of its rules fired: the round cap, the
    wall-clock deadline, a round truncated at the output cap or the context
    window, a model that answered nothing after its tools or whose call its
    provider would not hand over, an
    answer the channel's continuation policy still found unfinished
    (``unfinished``), a cancellation. Without the marker a
    consumer could not tell a finished answer from a loop cut mid-work, and
    would re-derive it by counting tool calls and reading a clock.

    Emitted on **every** exit, ``completed`` included, and by a response
    without tools too (``rounds`` 0), so "the stream ended" is never itself
    the signal. The one exception is a provider that streams text only (no
    structured streaming): its response without tools stays a stream of
    ``str``, and carries no record. It is the stream's last item, except on ``error``: the
    provider's exception follows it, and a consumer that stops reading at
    the marker closes the stream before the error reaches it. A consumer that
    only renders text keeps filtering on ``isinstance(chunk, str)`` and is
    unaffected.

    ``rounds`` is how many tool rounds ran before the stop, as
    ``ON_AI_RESPONSE`` counts them (``round_count``): a round the loop tried
    again without a call is none. ``usage`` is what the turn's generations
    used, summed over every round: with the reason, it is the turn's record,
    which the stream's consumer writes on the turn's last message, else its
    last row (RFC §6.4).

    ``max_rounds``, ``timeout_seconds``, ``budget_tokens`` and ``budget_usd``
    are the limits the turn ran under, so a consumer names the one a
    ``max_rounds``, ``timeout`` or ``budget_exceeded`` end hit without reading
    the channel: the budget is resolved per turn (the binding, then the turn's
    config, then the channel), which the channel cannot say. ``None`` is no
    such limit; a marker the channel did not build may leave them all unset.
    They ride the marker only: ``ON_AI_RESPONSE`` reports the reason and
    ``round_count``, not the limits.

    ``last_usage`` is what the turn's last generation used, ``None`` when it
    failed; ``usage_complete`` says whether every generation reported its
    input and output counters, ``None`` when the channel does not say; ``model``
    and ``provider`` name what the turn's last generation ran on, a fallback
    provider when it served it. They ride the turn's record too, as
    ``ai_last_usage``, ``ai_usage_complete``, ``ai_model`` and ``ai_provider``.
    """

    reason: LoopEndReason
    rounds: int = 0
    usage: dict[str, int] = field(default_factory=dict)
    max_rounds: int | None = None
    timeout_seconds: float | None = None
    budget_tokens: int | None = None
    budget_usd: float | None = None
    last_usage: dict[str, Any] | None = None
    usage_complete: bool | None = None
    model: str | None = None
    provider: str | None = None


#: Union of all marker types that may appear in a streaming response.
StreamMarker = (
    InstructionReadMarker
    | ToolCallStartMarker
    | ToolCallEndMarker
    | ThinkingDeltaMarker
    | UsageMarker
    | SegmentBreakMarker
    | LoopEndMarker
)

#: A single item in the streaming response: either a text delta or a marker.
StreamDelta = str | StreamMarker


def add_usage(total: dict[str, int], used: Mapping[str, Any]) -> None:
    """Add a generation's token counters into a turn's running *total*.

    Every integer counter is carried, not just input and output: cache reads
    and writes are what tell a re-read prefix apart from fresh input, and the
    two are billed an order of magnitude apart. A turn that kept only its final
    round's usage under-counts a multi-round loop by everything before the last.
    """
    for counter, value in used.items():
        if isinstance(value, int):
            total[counter] = total.get(counter, 0) + value


def reports_counters(used: Mapping[str, Any]) -> bool:
    """Whether a generation's usage holds its input and output counters."""
    return all(
        type(value := used.get(counter)) is int and value >= 0
        for counter in ("input_tokens", "output_tokens")
    )
