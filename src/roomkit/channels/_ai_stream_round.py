"""State and text handling for one streamed AI generation."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any, Protocol

from roomkit.channels._ai_coalescers import (
    _TextCoalescer,
    _ThinkingCoalescer,
    _ToolCallDeltaCoalescer,
)
from roomkit.channels._ai_resilience import _StreamRetryBoundary
from roomkit.channels._ai_stream_external_tools import _ExternalStreamTools
from roomkit.models.streaming import (
    StreamDelta,
    ThinkingDeltaMarker,
    ToolCallEndMarker,
    ToolCallStartMarker,
    UsageMarker,
)
from roomkit.providers.ai.base import (
    AIToolResultPart,
    StreamDone,
    StreamEvent,
    StreamTextDelta,
    StreamThinkingDelta,
    StreamToolCall,
    StreamToolCallDelta,
    StreamUsage,
)
from roomkit.providers.ai.finish_reason import FinishReason
from roomkit.providers.ai.round_parts import RoundTranscript, replayed
from roomkit.providers.utils import _aclose_stream
from roomkit.realtime.base import EphemeralEventType
from roomkit.tools._generation_wait import CUT, GenerationWait, _Cut
from roomkit.tools._outcome import OutcomeKind, ToolOutcome
from roomkit.tools.result import as_tool_result


@dataclass
class _StreamRoundState:
    """A generation's raw transcript and the fragments actually delivered."""

    # The reasoning text as it streamed, for the live windows and the turn's
    # report; the blocks a round replays live in the transcript.
    thinking_chunks: list[str] = field(default_factory=list)
    thinking_started: bool = False
    thinking_published: int = 0
    transcript: RoundTranscript = field(default_factory=RoundTranscript)
    reported: list[str] = field(default_factory=list)
    # The calls the loop serves; the provider's own are reported inline, then
    # replayed with their results beside the loop's (RFC §9.3).
    tool_calls: list[StreamToolCall] = field(default_factory=list)
    provider_calls: list[StreamToolCall] = field(default_factory=list)
    provider_results: list[AIToolResultPart] = field(default_factory=list)
    finish_reason: FinishReason | None = None
    refusal: str | None = None  # the provider's reason, when it refused
    # What the provider's done event kept of its own for the round's replay,
    # the model that answered and a refusal aside (RFC §6.4): the round's
    # message hands it back to the provider within the loop.
    replay: dict[str, Any] = field(default_factory=dict)
    cancelled: bool = False
    early_started: bool = False
    # The round's text when its latest early read was announced.
    early_text: str = ""
    # Whether the provider handed any event, a call the loop serves or text
    # a response schema holds included: its answer began, so it took the
    # request (RFC §6.4).
    received: bool = False
    # What the generation used, as its done event reports it, else what it
    # told before its end (a cut's included); empty when it reported nothing.
    usage: dict[str, Any] = field(default_factory=dict)
    # What the provider told it used before its end, and whether ``usage``
    # is its done event's, the generation's whole (RFC §6.4).
    told_usage: dict[str, Any] = field(default_factory=dict)
    usage_whole: bool = False

    def note_received(self) -> None:
        """The provider handed an event."""
        self.received = True

    @property
    def text(self) -> str:
        return self.transcript.text

    @property
    def thinking(self) -> str:
        return "".join(self.thinking_chunks)


class _PrefixDeduplicator:
    """Withhold a replayed prefix until new text or a mismatch settles it.

    A generation ending inside the prefix still gets its buffered text back:
    it may be the entire final answer. Only a prefix followed by new text is
    suppressed. The consumer decides when returned fragments are delivered.
    """

    def __init__(self, prefix: str) -> None:
        self._prefix = prefix
        self._active = bool(prefix)
        self._offset = 0
        self._buffer: list[str] = []

    def add(self, text: str) -> list[str]:
        """Return the fragments ready to deliver after this delta."""
        if not self._active:
            return [text]
        end = self._offset + len(text)
        if end <= len(self._prefix):
            if self._prefix[self._offset : end] == text:
                self._offset = end
                self._buffer.append(text)
                return []
            result = [*self._buffer, text]
        else:
            tail = self._prefix[self._offset :]
            if text[: len(tail)] == tail:
                remaining = text[len(tail) :]
                result = [remaining] if remaining else []
            else:
                result = [*self._buffer, text]
        self._active = False
        self._buffer.clear()
        return result

    def finish(self) -> list[str]:
        """Deliver a partial or exact prefix when no new text followed it."""
        result = self._buffer
        self._buffer = []
        return result


class _ThinkingWindowCloser(Protocol):
    async def __call__(
        self,
        coalescer: _ThinkingCoalescer,
        room_id: str,
        thinking_chunks: list[str],
        round_idx: int,
        *,
        published: int,
    ) -> int: ...


@dataclass
class _StreamRound:
    """Consume one generation and own its stream and observable windows.

    The turn chooses whether another round can run. This component only
    projects provider events and keeps the raw and delivered transcripts.
    A retry boundary starts a new composition attempt within the same round,
    and drops the reasoning of a try abandoned whole.
    """

    index: int
    room_id: str | None
    cancel_event: asyncio.Event
    # The turn's wait on its provider, which a Cancel cuts (RFC §21.3).
    generation: GenerationWait
    thinking_coalescer: _ThinkingCoalescer
    new_composition: Callable[[], _ToolCallDeltaCoalescer]
    publish_thinking: Callable[[EphemeralEventType, str, str, int], Awaitable[None]]
    close_thinking: _ThinkingWindowCloser
    record_usage: Callable[[dict[str, Any]], None]
    # The marker that hands the reader what the generation told it used
    # before its end (RFC §6.4).
    told: Callable[[dict[str, Any]], UsageMarker] | None = None
    text_coalescer: _TextCoalescer | None = None
    prefix: str = ""
    external_tools: _ExternalStreamTools | None = None
    # A call the loop serves, its intent taken out of its arguments, when
    # the agent asks its model for one (RFC §6.4).
    take_intent: Callable[[StreamToolCall], StreamToolCall] | None = None
    early_read: (
        Callable[[StreamToolCall, int], AsyncGenerator[ToolCallStartMarker, None]] | None
    ) = None
    state: _StreamRoundState = field(default_factory=_StreamRoundState, init=False)
    _composition: _ToolCallDeltaCoalescer = field(init=False)
    _dedup: _PrefixDeduplicator = field(init=False)

    def __post_init__(self) -> None:
        self._composition = self.new_composition()
        self._dedup = _PrefixDeduplicator(self.prefix)

    async def _end_thinking(self) -> None:
        state = self.state
        if not (state.thinking_started and state.thinking_chunks and self.room_id):
            return
        # Disarm before awaiting a publish: cleanup can itself be cancelled.
        state.thinking_started = False
        state.thinking_published = await self.close_thinking(
            self.thinking_coalescer,
            self.room_id,
            state.thinking_chunks,
            self.index,
            published=state.thinking_published,
        )

    async def _drop_reasoning(self) -> None:
        """Close the window of an attempt that showed reasoning alone and
        leave its reasoning out of the round: its subscribers and the channel
        rendering the stream read it, the round replays and reports only the
        reasoning of the attempt that answers (RFC §6.4)."""
        await self._end_thinking()
        state = self.state
        state.thinking_chunks = []
        state.thinking_published = 0
        state.transcript = RoundTranscript()

    async def _add_thinking(self, event: StreamThinkingDelta) -> None:
        state = self.state
        state.transcript.add_thinking(event)
        if not event.thinking:
            return
        if not state.thinking_started and self.room_id:
            state.thinking_started = True
            await self.publish_thinking(
                EphemeralEventType.THINKING_START, self.room_id, "", self.index
            )
        state.thinking_chunks.append(event.thinking)
        await self.thinking_coalescer.add(event.thinking)

    async def _add_text(self, event: StreamTextDelta) -> list[str]:
        """Record a text delta; the text it releases for delivery."""
        await self._end_thinking()
        self.state.transcript.add_text(event.text)
        released = list(self._dedup.add(event.text))
        self.state.reported.extend(released)
        await self._publish_text(released)
        return released

    async def _publish_text(self, texts: list[str]) -> None:
        if self.text_coalescer is None or not self.room_id:
            return
        for text in texts:
            await self.text_coalescer.add(text)

    async def _flush_text(self) -> None:
        if self.text_coalescer is not None and self.room_id:
            await self.text_coalescer.flush()

    async def close(self) -> None:
        """Close only opened windows, including when another close is cancelled."""
        try:
            await self._end_thinking()
            await self._flush_text()
        finally:
            if self.room_id:
                await self._composition.close()

    def _count_told(self) -> None:
        """Count, once, what a generation whose end reported no usage told
        before it: a cut's, a failure's, a done event's without counters
        (RFC §6.4)."""
        state = self.state
        if state.usage or not state.told_usage:
            return
        state.usage = dict(state.told_usage)
        self.record_usage(state.usage)

    async def _take_call(self, call: StreamToolCall) -> AsyncGenerator[StreamDelta, None]:
        """Keep a call for the loop to serve, or report the provider's own
        inline and keep it with its result for the next round's transcript."""
        self.state.transcript.add_call(call.id)
        external = self.external_tools
        if external is None or not external.takes(call):
            # Only a call the loop serves itself: the provider's own were
            # never shown the intent's property (RFC §6.4).
            taken = call if self.take_intent is None else self.take_intent(call)
            position = len(self.state.tool_calls)
            self.state.tool_calls.append(taken)
            if self.early_read is not None:
                async with aclosing(self.early_read(taken, position)) as starts:
                    async for marker in starts:
                        self.state.early_started = True
                        self.state.early_text = self.state.text
                        yield marker
            return
        async with aclosing(external.stream_call(call, self.index)) as deltas:
            async for delta in deltas:
                if isinstance(delta, ToolCallEndMarker):
                    self.state.provider_calls.append(
                        call.model_copy(update={"arguments": delta.arguments})
                    )
                    self.state.provider_results.append(provider_result(call, delta))
                yield delta

    async def _next(
        self, source: AsyncIterator[StreamEvent | _StreamRetryBoundary]
    ) -> StreamEvent | _StreamRetryBoundary | _Cut | None:
        """The provider's next event, :data:`CUT` when a Cancel cut the wait
        for it, ``None`` at the stream's end."""
        try:
            return await self.generation.next(source)
        except StopAsyncIteration:
            return None

    async def stream(
        self, source: AsyncIterator[StreamEvent | _StreamRetryBoundary]
    ) -> AsyncGenerator[StreamDelta, None]:
        """Yield on demand; the direct consumer must explicitly close this iterator."""
        state = self.state
        try:
            while (event := await self._next(source)) is not None:
                if event is CUT or self.cancel_event.is_set():
                    state.cancelled = True
                    await self.close()
                    return
                if isinstance(event, _StreamRetryBoundary):
                    if self.room_id:
                        await self._composition.close()
                        self._composition = self.new_composition()
                    if event.abandoned:
                        await self._drop_reasoning()
                elif isinstance(event, StreamThinkingDelta):
                    await self._add_thinking(event)
                    if event.thinking:
                        yield ThinkingDeltaMarker(thinking=event.thinking)
                elif isinstance(event, StreamTextDelta):
                    for text in await self._add_text(event):
                        yield text
                elif isinstance(event, StreamToolCallDelta):
                    await self._end_thinking()
                    await self._flush_text()
                    if self.room_id:
                        await self._composition.add(
                            event.index, event.id, event.name, len(event.arguments_delta)
                        )
                elif isinstance(event, StreamToolCall):
                    await self._flush_text()
                    async with aclosing(self._take_call(event)) as deltas:
                        async for delta in deltas:
                            yield delta
                elif isinstance(event, StreamUsage):
                    state.told_usage = dict(event.usage)
                    if self.told is not None:
                        yield self.told(state.told_usage)
                elif isinstance(event, StreamDone):
                    state.finish_reason = event.finish_reason
                    state.refusal = event.metadata.get("refusal")
                    state.replay = replayed(event.metadata)
                    if event.usage:
                        state.usage = event.usage
                        state.usage_whole = True
                        self.record_usage(event.usage)

            finished = list(self._dedup.finish())
            state.reported.extend(finished)
            await self._publish_text(finished)
            for text in finished:
                yield text
            await self.close()
        finally:
            self._count_told()
            try:
                await _aclose_stream(source)
            finally:
                await self.close()


def provider_result(call: StreamToolCall, end: ToolCallEndMarker) -> AIToolResultPart:
    """The part the model reads of a call the provider served: its result, as
    the end row states it."""
    outcome = end.outcome or ("failed" if end.status == "failed" else "served")
    return ToolOutcome(OutcomeKind(outcome), as_tool_result(end.result or "")).as_part(
        call.id, call.name
    )
