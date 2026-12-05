"""Two-tier summarizing memory provider.

Tier 1 (cheap): Proactively truncates large event bodies in older messages
when total tokens exceed a low threshold (~50% capacity). No LLM call.

Tier 2 (expensive): Summarizes older events via a lightweight LLM when
total tokens exceed a high threshold (~85% capacity). Supports chained
summaries — if a prior summary exists, it is incorporated into the new one.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import dataclass, replace

from roomkit.memory._summary import (
    SummaryLines,
    is_summary,
    message_lines,
    summary_message,
    summary_request,
)
from roomkit.memory._summary_chain import SummaryChains, chain_for
from roomkit.memory._turn_budget import history_event_costs, turn_history_budget
from roomkit.memory._turn_labels import labels_sent
from roomkit.memory._wrapper import _MemoryWrapper
from roomkit.memory.base import MemoryProvider, MemoryResult, _without_current_event
from roomkit.memory.token_estimator import (
    estimate_message_tokens,
    estimate_notes_tokens,
)
from roomkit.models.context import RoomContext
from roomkit.models.event import RoomEvent, TextContent
from roomkit.providers.ai.base import BILLED_USAGE_COUNTERS, AIContext, AIMessage, AIProvider

logger = logging.getLogger("roomkit.memory.summarizing")

_MAX_CACHE_ENTRIES = 200

_INSTRUCTION = (
    "Summarize this conversation concisely. Focus on: decisions made, "
    "key findings, tool results, errors encountered, and current task state. "
    "Be specific about names, error messages, and action outcomes."
)


class SummarizingMemory(_MemoryWrapper):
    """Two-tier memory provider that proactively manages context budget.

    Wraps an inner ``MemoryProvider`` (typically ``SlidingWindowMemory``)
    and applies two tiers of context reduction:

    * **Tier 1** — truncate large event bodies in older messages when total
      estimated tokens exceed ``tier1_ratio`` of the history's budget.
    * **Tier 2** — summarize older events via a lightweight AI provider when
      total tokens still exceed ``tier2_ratio`` of it.

    Then the oldest events are dropped until the result fits the budget. The
    budget is what ``max_context_tokens``, the model's window, leaves once
    the rest of the turn is in it (RFC §20): read for an AI channel's turn,
    the input the channel measured (:func:`current_turn_footprint`) and the
    turn's reply budget; the current event.

    Parameters:
        inner: The wrapped memory provider.
        provider: A lightweight AI provider for summarization (e.g. Haiku).
        max_context_tokens: The model's context window.
        tier1_ratio: Fraction of the history's budget that triggers tier-1 truncation.
        tier2_ratio: Fraction of the history's budget that triggers tier-2 summarization.
        truncate_chars: Max characters per old event body in tier 1.
        summary_max_tokens: Max tokens for the LLM summary response.
        min_events: Minimum events to keep before summarizing (tier 2).
        summary_cache_ttl_seconds: TTL for cached summaries.
    """

    def __init__(
        self,
        inner: MemoryProvider,
        provider: AIProvider,
        max_context_tokens: int,
        *,
        tier1_ratio: float = 0.50,
        tier2_ratio: float = 0.85,
        truncate_chars: int = 2000,
        summary_max_tokens: int = 1000,
        min_events: int = 5,
        summary_cache_ttl_seconds: float = 1800.0,
    ) -> None:
        super().__init__(inner)
        self._provider = provider
        self._max_context_tokens = max_context_tokens
        self._tier1_ratio = tier1_ratio
        self._tier2_ratio = tier2_ratio
        self._truncate_chars = truncate_chars
        self._summary_max_tokens = summary_max_tokens
        self._min_events = min_events
        self._cache_ttl = summary_cache_ttl_seconds
        self._summary_cache: dict[str, tuple[float, str]] = {}
        self._chains = SummaryChains(summary_cache_ttl_seconds, _MAX_CACHE_ENTRIES)

    @property
    def name(self) -> str:
        return f"SummarizingMemory({self._inner.name})"

    async def retrieve(
        self,
        room_id: str,
        current_event: RoomEvent,
        context: RoomContext,
        *,
        channel_id: str | None = None,
    ) -> MemoryResult:
        inner_result = await self._inner.retrieve(
            room_id, current_event, context, channel_id=channel_id
        )
        inner_result = _without_current_event(inner_result, current_event)
        # Each turn counted as it is sent, with its label where the
        # conversation labels it (RFC §20.3).
        labels = labels_sent(context, inner_result.events, current_event, channel_id)
        budget = self._history_budget(current_event, labels)
        # The summary this memory last built for the room stands for the
        # turns it covers, which the read goes on from (RFC §20.3).
        now = asyncio.get_running_loop().time()
        chain = self._chains.get(room_id, channel_id, now)
        if chain is not None and not (
            chain.holds(context) and chain.reaches(inner_result.events, context, current_event)
        ):
            # A room created again, a turn it covers deleted or changed, or
            # turns after it the window no longer holds.
            self._chains.drop(room_id, channel_id)
            chain = None
        result = chain.carried(inner_result) if chain is not None else inner_result
        events = result.events

        # What the inner provider injects occupies the window: its messages
        # and the turn's notes, which no tier can cut.
        msg_tokens = self._injected_tokens(result)
        total_tokens = msg_tokens + self._estimate_events_tokens(events, labels)

        # Tier 1: proactive truncation of old event bodies (no LLM call)
        tier1_threshold = int(budget * self._tier1_ratio)
        if total_tokens > tier1_threshold and len(events) > 1:
            events = self._apply_tier1(events)
            total_tokens = msg_tokens + self._estimate_events_tokens(events, labels)

        # Tier 2: LLM-based summarization
        tier2_threshold = int(budget * self._tier2_ratio)
        result = replace(result, events=events)
        if total_tokens > tier2_threshold and len(events) > self._min_events:
            lines = SummaryLines(context, current_event, channel_id)
            cut = _Cut(tier2_threshold - self._summary_max_tokens, labels)
            result, summarized = await self._apply_tier2(room_id, result, cut, lines)
            built = chain_for(*summarized, context) if summarized is not None else None
            if built is not None:
                self._chains.put(room_id, channel_id, built.after(chain), now)
        return self._enforce_budget(result, budget, labels)

    async def compact(
        self,
        room_id: str,
        history: list[AIMessage],
        *,
        usage: dict[str, int],
        channel_id: str | None = None,
    ) -> list[AIMessage] | None:
        """Tier 2 between two tool rounds, on the size the round's generation
        measured (RFC §20.3).

        Past ``tier2_ratio`` of ``max_context_tokens``, what *usage* counts
        (the round's request and its reply), the older messages of *history*
        are summarized by the memory's provider, a prior summary among them
        carried into the new one, and the latest are kept whole: those that
        fit what the history must give back to come under the threshold, the
        summary's ``summary_max_tokens`` paid for, ``min_events`` of them at
        least, a call's results never kept without their call. Tier 1 does
        not run between rounds. A generation that reported no usage compacts
        nothing, and the memory this one wraps is not asked."""
        measured = sum(int(usage.get(counter) or 0) for counter in BILLED_USAGE_COUNTERS)
        threshold = int(self._max_context_tokens * self._tier2_ratio)
        if measured <= threshold or len(history) <= self._min_events:
            return None
        costs = [estimate_message_tokens(message) for message in history]
        kept_budget = sum(costs) - (measured - threshold) - self._summary_max_tokens
        keep_from = _with_its_call(history, _kept_within(costs, kept_budget, self._min_events))
        if keep_from == 0:
            return None
        summarized = history[:keep_from]
        prior_summary = self._extract_prior_summary(summarized)
        texts = message_lines([message for message in summarized if not is_summary(message)])
        summary = await self._summary(room_id, texts, prior_summary, len(summarized))
        return [summary_message(summary), *history[keep_from:]]

    def _history_budget(self, current_event: RoomEvent, labels: dict[str, str]) -> int:
        """What the history may take of the window in *current_event*'s turn:
        ``max_context_tokens`` less the input the AI channel measured, the
        turn's reply budget and the current event, with its label (RFC §20).
        The tiers' thresholds are fractions of it, and the result is kept
        within it."""
        return turn_history_budget(
            max_context_tokens=self._max_context_tokens,
            safety_margin_ratio=0.0,
            current_event=current_event,
            labels=labels,
        )

    # -- Tier 1: truncation -----------------------------------------------------

    def _apply_tier1(self, events: list[RoomEvent]) -> list[RoomEvent]:
        """Truncate large text bodies in the older half of events."""
        midpoint = len(events) // 2
        result: list[RoomEvent] = []

        for i, event in enumerate(events):
            if i >= midpoint:
                result.append(event)
                continue

            if not isinstance(event.content, TextContent):
                result.append(event)
                continue

            if len(event.content.body) <= self._truncate_chars:
                result.append(event)
                continue

            # Annotation replaces tail content, never extends total length
            annotation = f"\n[... truncated from {len(event.content.body)} chars ...]"
            cutoff = max(0, self._truncate_chars - len(annotation))
            truncated_body = event.content.body[:cutoff] + annotation
            new_content = event.content.model_copy(update={"body": truncated_body})
            result.append(event.model_copy(update={"content": new_content}))

        return result

    # -- Tier 2: summarization --------------------------------------------------

    async def _apply_tier2(
        self, room_id: str, result: MemoryResult, cut: _Cut, lines: SummaryLines
    ) -> tuple[MemoryResult, tuple[str, list[RoomEvent], list[str]] | None]:
        """Summarize *result*'s older events, a prior summary among its
        messages carried into the new one, and keep the latest that fit
        *cut*, ``min_events`` of them at least; the event that passes it is
        summarized, never kept for the final cut to drop unsummarized.
        *result*'s other messages and notes are kept as they are. Also gives
        what it summarized, for the chain the room's next read goes on from:
        the summary, the turns it covers and the speakers its lines named."""
        events = result.events
        keep_from = _kept_within(
            history_event_costs(events, cut.labels), cut.budget, self._min_events
        )
        if keep_from == 0:
            return result, None
        trimmed = events[:keep_from]
        kept = events[keep_from:]
        lines = replace(lines, kept=tuple(kept))
        prior_summary = self._extract_prior_summary(result.messages)
        summary = await self._summary(room_id, lines(trimmed), prior_summary, len(trimmed))
        non_summary = [m for m in result.messages if not is_summary(m)]
        named = lines.named(trimmed)
        summarized = replace(
            result,
            messages=[*non_summary, summary_message(summary)],
            events=kept,
            speakers=sorted({*result.speakers, *named}),
        )
        return summarized, (summary, trimmed, named)

    async def _summary(
        self, room_id: str, event_texts: list[str], prior_summary: str | None, count: int
    ) -> str:
        """Generate or retrieve a cached summary of *count* turns read as
        *event_texts*, the lines the summarizer reads."""
        # Content-derived cache key to avoid cross-room and temporal collisions:
        # the lines as the summarizer reads them, which name the turns' authors
        # for the agent the summary is for. A lone surrogate, which no UTF-8
        # holds, is hashed as it is (RMK-2570).
        cache_key = hashlib.md5(
            "\n".join([room_id, prior_summary or "", *event_texts]).encode(
                "utf-8", "surrogatepass"
            ),
            usedforsecurity=False,
        ).hexdigest()
        now = asyncio.get_running_loop().time()

        if cache_key in self._summary_cache:
            cached_ts, cached_summary = self._summary_cache[cache_key]
            if now - cached_ts < self._cache_ttl:
                return cached_summary
            # Expired — remove stale entry
            del self._summary_cache[cache_key]

        # Evict oldest entries if cache exceeds cap
        if len(self._summary_cache) >= _MAX_CACHE_ENTRIES:
            oldest_key = next(iter(self._summary_cache))
            del self._summary_cache[oldest_key]

        prompt = summary_request(_INSTRUCTION, event_texts, prior_summary)
        try:
            response = await self._provider.generate(
                AIContext(
                    messages=[AIMessage(role="user", content=prompt)],
                    system_prompt="You are a conversation summarizer. Be concise and factual.",
                    temperature=0.0,
                    max_tokens=self._summary_max_tokens,
                )
            )
            summary = response.content.strip() or "[Summary generation failed]"
        except Exception as exc:
            logger.warning("Failed to generate summary: %s", exc)
            summary = f"[Earlier conversation with {count} messages \u2014 summary unavailable]"

        self._summary_cache[cache_key] = (now, summary)
        return summary

    # -- Budget enforcement -----------------------------------------------------

    def _enforce_budget(
        self, result: MemoryResult, budget: int, labels: dict[str, str]
    ) -> MemoryResult:
        """Drop oldest events until total tokens fits within *budget*."""
        msg_tokens = self._injected_tokens(result)
        events = list(result.events)

        total = msg_tokens + self._estimate_events_tokens(events, labels)
        while total > budget and len(events) > 1:
            events.pop(0)
            total = msg_tokens + self._estimate_events_tokens(events, labels)

        if events is not result.events:
            return replace(result, events=events)
        return result

    # -- Helpers ----------------------------------------------------------------

    @staticmethod
    def _injected_tokens(result: MemoryResult) -> int:
        """What *result* puts in the window besides its events: its messages
        and the turn's notes, neither of which a tier trims."""
        messages = sum(estimate_message_tokens(m) for m in result.messages)
        return messages + estimate_notes_tokens(result.notes)

    @staticmethod
    def _extract_prior_summary(messages: list[AIMessage]) -> str | None:
        """Extract text from a prior summary message, if any."""
        for msg in messages:
            if is_summary(msg):
                return str(msg.content)
        return None

    @staticmethod
    def _estimate_events_tokens(events: list[RoomEvent], labels: dict[str, str]) -> int:
        """*events*' tokens as they are sent, with what the history replays
        with them (RFC §20)."""
        return sum(history_event_costs(events, labels))

    async def clear(self, room_id: str) -> None:
        await super().clear(room_id)
        # Invalidate cached summaries for this room — cache keys are hashes,
        # so we clear all entries (room_id is baked into the hash input).
        # For targeted invalidation we'd need a secondary index, but the
        # TTL + cap already bound the cache size.
        self._summary_cache.clear()
        self._chains.forget(room_id)

    async def close(self) -> None:
        # The summarizing provider it was handed stays its owner's (RFC §20.3).
        await super().close()


@dataclass(frozen=True)
class _Cut:
    """Where tier 2 cuts a read: what the kept events may take, each counted
    as it is sent (*labels*)."""

    budget: int
    labels: dict[str, str]


def _kept_within(costs: list[int], budget: int, min_kept: int) -> int:
    """Where the kept items start: the latest whose *costs* fit *budget*,
    *min_kept* of them at least; ``0`` when they all fit. The item that
    passes the budget is not kept: it is summarized."""
    running = 0
    start = len(costs)
    for i in range(len(costs) - 1, -1, -1):
        running += costs[i]
        if running > budget and len(costs) - i > min_kept:
            break
        start = i
    return start


def _with_its_call(history: list[AIMessage], index: int) -> int:
    """*index*, moved back past the tool results there to the call they
    answer, which the kept messages then start with."""
    while 0 < index < len(history) and history[index].role == "tool":
        index -= 1
    return index
