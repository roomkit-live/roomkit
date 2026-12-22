"""InboundStreamingMixin — streaming response handling outside the room lock."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, MutableMapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable
from uuid import uuid4

from roomkit.core._closing import ended_by_close
from roomkit.core._failure_log import log_failure
from roomkit.core._reentrance import delivering
from roomkit.core._room_turns import stop_turn, until_turn_starts
from roomkit.core.event_router import stream_turn_entry, unanswered
from roomkit.core.exceptions import RoomNotFoundError, error_type_name
from roomkit.core.lanes import DeliveryCascade
from roomkit.core.mixins._response_reader import ResponseReader
from roomkit.core.mixins._stream_reach import reads_the_stream
from roomkit.core.mixins._streaming_segments import (
    FOLLOWS_INDEX,
    LaneSink,
    SegmentWriter,
    TurnScope,
)
from roomkit.core.mixins.helpers import HelpersMixin, _unless_created_again
from roomkit.core.task_utils import cancel_reason
from roomkit.core.visibility import answer_scope, answers_reach
from roomkit.models.enums import EventDirection
from roomkit.models.event import EventSource, RoomEvent, TextContent
from roomkit.models.response_metadata import (
    ResponseMetadata,
    add_turn_entry,
    merge_caller_record,
    merge_channel_record,
)
from roomkit.models.streaming import LoopEndMarker, ThinkingDeltaMarker, UsageMarker
from roomkit.providers.utils import _aclose_stream

if TYPE_CHECKING:
    from roomkit.channels.base import Channel
    from roomkit.core.event_router import EventRouter, StreamingResponse
    from roomkit.core.hooks import HookEngine
    from roomkit.models.channel import ChannelBinding
    from roomkit.models.context import RoomContext
    from roomkit.models.hook import InjectedEvent
    from roomkit.store.base import ConversationStore

logger = logging.getLogger("roomkit.framework")


@dataclass
class _StreamingResult:
    """Result of handling a streaming response.

    ``error`` is the exception raised while consuming the response stream
    (provider/transport failure), captured so the inbound pipeline can surface
    it to a headless caller. ``None`` when the stream completed.
    """

    events: list[RoomEvent] = field(default_factory=list)
    error: Exception | None = None


@runtime_checkable
class InboundStreamingHost(Protocol):
    """Contract: capabilities a host class must provide for InboundStreamingMixin.

    Attributes provided by the host's ``__init__``:
        _store: Conversation store for event persistence.
        _channels: Channel registry.
        _hook_engine: Hook engine for AFTER_BROADCAST / ON_ERROR hooks.
        _max_chain_depth: Maximum chain depth to prevent infinite loops.

    Methods provided by the host class (RoomKit):
        _get_router: Lazily create / return the ``EventRouter`` for broadcast.
    """

    _store: ConversationStore
    _channels: dict[str, Channel]
    _hook_engine: HookEngine
    _max_chain_depth: int

    def _get_router(self) -> EventRouter: ...

    async def _lane_injected_events(
        self,
        injected_events: list[InjectedEvent],
        room_id: str,
        cascade: DeliveryCascade,
        *,
        cause: RoomEvent,
    ) -> None: ...


async def _close_handed_stream(segments: Any, room_id: str) -> None:
    """Close the stream a channel was handed, wherever it stopped reading it.

    Closing a stream already ended is a no-op. One a channel left a read of
    running cannot be closed from here: that is logged, not raised.
    """
    try:
        await segments.aclose()
    except Exception:
        logger.warning(
            "Could not close the stream handed to the channel (room %s)", room_id, exc_info=True
        )


async def _deliver_cut(
    channel: Channel,
    event: RoomEvent,
    row: RoomEvent | None,
    binding: ChannelBinding,
    context: RoomContext,
) -> None:
    """Hand a channel cut mid-stream its stream's end; what it raises is its
    own, logged: the cancellation goes on (RFC §12.2 step 13s)."""
    try:
        await channel.deliver_cut(event, row, binding, context)
    except Exception as exc:
        log_failure(
            logger,
            exc,
            f"streaming channel {binding.channel_id} ending a cut stream in room {event.room_id}",
        )


class InboundStreamingMixin(HelpersMixin):
    """Streaming response handling extracted from the inbound pipeline.

    These methods run outside the room lock so that streaming delivery
    (e.g. TTS playback) does not block other ``process_inbound`` calls.

    Host contract: :class:`InboundStreamingHost`.
    """

    _store: ConversationStore
    _channels: dict[str, Channel]
    _hook_engine: HookEngine
    _max_chain_depth: int

    # Cross-mixin method — attribute annotation avoids MRO shadowing
    _commit_and_deliver: Any  # LaneExecutionMixin
    _lane_injected_events: Any  # InjectedEventsMixin
    _store_past_reentry_cap: Any  # LaneExecutionMixin

    # Stub for cross-mixin call — implemented by RoomKit._get_router().
    def _get_router(self) -> EventRouter: ...

    _discussions: dict[str, Any]  # rooms a discussion holds (RFC §19.7.5)

    def _discussion_silence(self, room_id: str, channel_id: str) -> Any:
        """The silence token a stream of *channel_id* is held back on, when a
        discussion holds the room and the channel is one of its agents (RFC
        §19.7.5); None otherwise."""
        discussion = self._discussions.get(room_id)
        return discussion.silence_for(channel_id) if discussion is not None else None

    async def _handle_streaming_response(
        self,
        router: EventRouter,
        sr: StreamingResponse,
        room_id: str,
        *,
        cascade: DeliveryCascade,
        response_events: list[RoomEvent] | None = None,
    ) -> _StreamingResult | None:
        """Consume a streaming response, pipe to streaming channels, store segments."""
        # A nested reader and its caller start in lane order. A slow
        # store read must not hand the caller's stream to the target
        # first. Release before any model, transport or segment work.
        async with cascade.budget.stream_setup:
            context = await self._stream_context(room_id, sr)
            if context is None:
                return None
            # The rows take the trigger's thread parent, rooted once for the run
            # (RFC §10.1 step 8): a root deleted since is not named.
            scope = TurnScope.answering(await self._with_thread_root(room_id, sr.trigger_event))
            follows_index = await self._latest_index(room_id)
        streaming_targets = self._find_streaming_targets(router, sr, context)

        logger.debug(
            "Streaming targets for room %s: %d found",
            room_id,
            len(streaming_targets),
        )

        # One cascade for the whole response: each segment's delivery is
        # enqueued without waiting (blocking the generator on an SMS round
        # trip would stall the stream), and the run is awaited once, after
        # the stream. It is the caller's cascade, so a stream another agent
        # starts in answer to a segment joins the caller's reading.
        # Only the first target streams (V1, below); any other
        # streaming-capable channel is an ordinary recipient.
        streamed_to: set[str] = (
            {streaming_targets[0][1].channel_id} if streaming_targets else set()
        )
        correlation_id = uuid4().hex
        writer = self._segment_writer(
            sr,
            room_id,
            LaneSink(
                self,
                room_id=room_id,
                context=context,
                cascade=cascade,
                room_created_at=sr.room_created_at,
            ),
            scope,
            correlation_id=correlation_id,
            streamed_to=streamed_to,
            response_events=response_events,
            follows_index=follows_index,
        )

        reader = ResponseReader(sr.stream)

        stream_error: Exception | None = None
        if streaming_targets:
            channel, binding = streaming_targets[0]  # V1: single target
            stream_error = await self._stream_to_target(
                channel,
                binding,
                self._stream_placeholder(sr, room_id, scope, correlation_id, follows_index),
                sr,
                writer,
                reader,
                context,
                correlation_id=correlation_id,
                caller_logs=cascade.caller_logs_failure_of(sr, rendered=True),
            )
        else:
            # No streaming targets (e.g. a PII-locked / edge agent whose stream
            # send fn was withheld, or a headless one-shot call whose only
            # transport is also the source) — still consume the stream to drive
            # persistence via markers. Under the SAME error contract as the
            # streaming branch above: a failure (context overflow, provider
            # error) must fire ON_ERROR so the error reaches the ON_ERROR hooks
            # (which classify + surface it) AND be returned to the caller via
            # ``_StreamingResult.error``, instead of vanishing with no card.
            try:
                await writer.drain(reader)
            except Exception as exc:
                stream_error = exc
                await self._report_stream_failure(
                    exc,
                    f"stream consumption (no targets) of {sr.source_channel_id} "
                    f"for room {room_id}",
                    sr,
                    context,
                    correlation_id=correlation_id,
                    caller_logs=cascade.caller_logs_failure_of(sr, rendered=False),
                )

        # Every segment's delivery set, awaited once now that the stream is
        # done — the run's completion is what the caller's turn waits on.
        await cascade.wait()
        await writer.write_owed_record()

        if not writer.persisted and stream_error is None:
            return None

        return _StreamingResult(events=writer.persisted, error=stream_error)

    def _segment_writer(
        self,
        sr: StreamingResponse,
        room_id: str,
        sink: LaneSink,
        scope: TurnScope,
        *,
        correlation_id: str,
        streamed_to: set[str],
        response_events: list[RoomEvent] | None,
        follows_index: int | None,
    ) -> SegmentWriter:
        """The writer of the rows of *sr*, a response in *room_id* within *scope*.

        Each row reads the room's context at its commit (*sink*, a LaneSink),
        so what changed during the stream holds from the next row (RFC §7.5
        rule 1, §10.1 step 12, §10.2).
        """
        return SegmentWriter(
            self,
            sr,
            sink,
            room_id=room_id,
            chain_depth=scope.chain_depth,
            visibility=scope.visibility,
            response_visibility=scope.response_visibility,
            correlation_id=correlation_id,
            parent_event_id=scope.parent_event_id,
            streamed_to=streamed_to,
            response_events=response_events,
            silent=self._discussion_silence(room_id, sr.source_channel_id),
        ).following(follows_index)

    @staticmethod
    def _stream_placeholder(
        sr: StreamingResponse,
        room_id: str,
        scope: TurnScope,
        correlation_id: str,
        follows_index: int | None,
    ) -> RoomEvent:
        """The empty event a streaming channel renders the response under; it
        names the row the response's first text follows (RFC §6.4)."""
        return RoomEvent(
            room_id=room_id,
            source=EventSource(
                channel_id=sr.source_channel_id,
                channel_type=sr.source_channel_type,
                direction=EventDirection.OUTBOUND,
            ),
            content=TextContent(body=""),
            chain_depth=scope.chain_depth,
            visibility=scope.visibility,
            correlation_id=correlation_id,
            parent_event_id=scope.parent_event_id,
            responds_to=sr.trigger_event.id,
            metadata={} if follows_index is None else {FOLLOWS_INDEX: follows_index},
        )

    async def _stream_to_target(
        self,
        channel: Channel,
        binding: ChannelBinding,
        placeholder: RoomEvent,
        sr: StreamingResponse,
        writer: SegmentWriter,
        reader: ResponseReader,
        context: RoomContext,
        *,
        correlation_id: str,
        caller_logs: bool,
    ) -> Exception | None:
        """Hand the response to the channel that streams it; the failure it ended on, if any.

        Text deltas drive the channel's live rendering; the rows the writer
        commits reach it inline, interleaved between the chunks, the text the
        response ends on included, failed or not (RFC §12.2 step 13s).
        """
        room_id = placeholder.room_id
        segments = writer.stream(reader)
        try:
            channel_error = await self._deliver_segments(
                channel, binding, placeholder, segments, sr, writer, reader, context
            )
            failure = await self._end_failed_stream(writer, reader, channel_error)
        finally:
            # On every exit: a channel that failed, or stopped reading at the
            # failed text's row, leaves it suspended, and nothing else closes it.
            await _close_handed_stream(segments, room_id)
        if failure is not None:
            if channel_error is not None and channel_error is not failure:
                log_failure(
                    logger,
                    channel_error,
                    f"streaming channel {binding.channel_id} handling the failed response "
                    f"of {sr.source_channel_id} in room {room_id}",
                )
            await self._report_stream_failure(
                failure,
                f"streaming delivery of {sr.source_channel_id} to {binding.channel_id} "
                f"for room {room_id}",
                sr,
                context,
                correlation_id=correlation_id,
                caller_logs=caller_logs,
            )
        return failure

    async def _deliver_segments(
        self,
        channel: Channel,
        binding: ChannelBinding,
        placeholder: RoomEvent,
        segments: AsyncIterator[
            str | ThinkingDeltaMarker | UsageMarker | RoomEvent | LoopEndMarker
        ],
        sr: StreamingResponse,
        writer: SegmentWriter,
        reader: ResponseReader,
        context: RoomContext,
    ) -> Exception | None:
        """Run the channel's deliver_stream over *segments*; the error it raised, if any."""
        reading = True
        try:
            error = await self._hand_segments(
                channel, binding, placeholder, segments, sr, writer, context
            )
            reading = False
            if error is not None:
                return error
            if writer.read_to_end or writer.failure is not None:
                return None
            if writer.withdrawn:
                # The room stopped letting the channel read the response
                # (RFC §7.2, §7.5): the turn goes on, its rows delivered as
                # their plans say.
                await writer.read_rest(reader)
                return None
            # A transport that hands back early (every voice session barged
            # in, RFC §12.2 step 13s; or one that never reads it at all) left
            # the response unread: it is closed and stored cancelled.
            await self._stop_unread_stream(segments, sr, reader, writer, placeholder.room_id)
        except asyncio.CancelledError as cut:
            # A turn interrupted on purpose (the console's Esc). What was
            # already streamed is on the user's screen, so the timeline
            # MUST hold it too: dropping it would leave the room
            # disagreeing with what the human read, and the agent's next
            # context missing what it already said. Not an error — nobody
            # failed — so ON_ERROR stays silent and the cancellation
            # propagates untouched.
            row = None
            try:
                row = await writer.end_cancelled(reader, cancel_reason(cut))
            finally:
                if reading and not writer.handed_end:
                    # The cut found the channel reading its stream: it learns
                    # the stream's end, and the row the stream can no longer
                    # carry (RFC §12.2 step 13s), even when storing it failed.
                    await _deliver_cut(channel, placeholder, row, binding, context)
            raise
        except Exception as exc:
            return exc
        return None

    @staticmethod
    async def _hand_segments(
        channel: Channel,
        binding: ChannelBinding,
        placeholder: RoomEvent,
        segments: AsyncIterator[
            str | ThinkingDeltaMarker | UsageMarker | RoomEvent | LoopEndMarker
        ],
        sr: StreamingResponse,
        writer: SegmentWriter,
        context: RoomContext,
    ) -> Exception | None:
        """Hand *segments* to the channel's deliver_stream; the error it raised,
        if any. Once the room stopped letting the channel read the response,
        what it raises after is its own: logged, and the turn goes on for
        the others (RFC §7.5)."""
        try:
            await channel.deliver_stream(segments, placeholder, binding, context)
        except Exception as exc:
            if not writer.withdrawn:
                return exc
            log_failure(
                logger,
                exc,
                f"streaming channel {binding.channel_id} after the room stopped it reading "
                f"the response of {sr.source_channel_id} in room {placeholder.room_id}",
            )
        return None

    @staticmethod
    async def _end_failed_stream(
        writer: SegmentWriter, reader: ResponseReader, channel_error: Exception | None
    ) -> Exception | None:
        """Write what a failed stream leaves; the failure that is the turn's, if any.

        The response's own failure is the turn's, even when its channel
        swallowed it or raised another error on top of it. Its open calls are
        closed here, outside the read the channel may have cancelled
        (RFC §12.2 step 13s).
        """
        if writer.failure is not None:
            await writer.end_failed(reader)
            return writer.failure
        if channel_error is None:
            return None
        # The channel failed, not the response: what it was handed may not
        # all have been rendered, so the text it leaves goes out as an
        # ordinary event, to everyone.
        writer.stream_lost()
        await writer.end_failed(reader)
        return channel_error

    async def _report_stream_failure(
        self,
        exc: Exception,
        what: str,
        sr: StreamingResponse,
        context: RoomContext,
        *,
        correlation_id: str,
        caller_logs: bool = False,
    ) -> None:
        """Log a response stream's failure once, then fire ON_ERROR as its
        source; a failure that is the kit's own close is expected, and only
        noted at debug (RFC §12.10.4)."""
        room_id = context.room.id
        if ended_by_close(self, exc):
            logger.debug("%s ended as the kit closed: %s", what, exc)
            return
        log_failure(
            logger,
            exc,
            what,
            caller_logs=caller_logs,
            extra={"room_id": room_id, "channel_id": sr.source_channel_id},
        )
        await self._fire_stream_error_hook(exc, room_id, context, sr, correlation_id)

    @staticmethod
    async def _stop_unread_stream(
        segments: Any,
        sr: StreamingResponse,
        reader: ResponseReader,
        writer: SegmentWriter,
        room_id: str,
    ) -> None:
        """Close a response its transport stopped reading, keep what it produced.

        The open tool round is settled first: a round already executing is let
        finish and its results stored, one that had not started never does
        (RFC §12.2 step 13s). Then the generation is closed, so no token is
        produced and no tool call starts past this point, and the text already
        produced is stored, marked like any interrupted turn. A failure while closing is
        the provider's finalizer, not the response's: it is logged and the
        text is still stored as cancelled. A turn that waited its place in the
        room keeps it until that text is stored (RFC §6.4).
        """
        await writer.close_calls(await reader.stop())
        try:
            await segments.aclose()
            await stop_turn(sr.stream)
        except Exception:
            logger.exception("Closing an unread response stream failed for room %s", room_id)
        writer.end_stopped()
        await writer.flush_text(cancelled=True)

    async def _fire_stream_error_hook(
        self,
        exc: Exception,
        room_id: str,
        context: RoomContext,
        sr: StreamingResponse,
        correlation_id: str,
    ) -> None:
        """Fire ON_ERROR for a response stream that failed, as its source."""
        await self._fire_error_hook(
            room_id,
            context,
            EventSource(channel_id=sr.source_channel_id, channel_type=sr.source_channel_type),
            error=str(exc),
            error_type=error_type_name(exc),
            error_category="streaming",
            chain_depth=sr.trigger_event.chain_depth + 1,
            visibility=answers_reach(sr.trigger_event),
            correlation_id=correlation_id,
            parent_event_id=sr.trigger_event.parent_event_id,
            responds_to=sr.trigger_event.id,
        )

    def _find_streaming_targets(
        self,
        router: Any,
        sr: Any,
        context: RoomContext,
    ) -> list[Any]:
        """Find transport channels that support streaming delivery.

        No target for a source that cannot write (RFC §7.5 rule 2): a read-only
        agent's stream is read to its end, each row stored BLOCKED by the
        commit gate, and nothing of it is piped live.
        """
        source_binding = context.get_binding(sr.source_channel_id)
        response_vis = answer_scope(sr.trigger_event.response_visibility)
        targets: list[Any] = []
        for binding in context.bindings:
            if not reads_the_stream(source_binding, binding, response_vis):
                continue
            channel = router.get_channel(binding.channel_id)
            # Asked per room: a channel can hold streaming clients for one room
            # and none for another, and only the room being delivered counts.
            supports = (
                channel.supports_streaming_delivery_for(binding.room_id) if channel else False
            )
            if channel and supports:
                targets.append((channel, binding))
        return targets

    async def _process_streaming_responses(
        self,
        cascade: DeliveryCascade,
        room_id: str,
        *,
        response_events: list[RoomEvent] | None = None,
    ) -> tuple[Exception | None, ResponseMetadata]:
        """Read every stream of *cascade*, the ones added while reading included.

        Handles streaming responses outside the room lock.

        Streaming delivery (TTS playback) can take seconds. Running it outside
        the lock allows other process_inbound calls to proceed concurrently,
        preventing continuous STT echo from being queued behind the lock.

        Each segment commits and reaches the non-streaming channels through
        the room's delivery lane as it is produced (RFC §10.2 — the lane is
        the room's single ordering authority, and its executor fires each
        segment's AFTER_BROADCAST once that segment's delivery set has run,
        step 16). Broadcasting the run in one batch after the stream would let
        the cursor run ahead of the deliveries.

        Returns the first response-stream failure encountered (so the inbound
        pipeline can surface it to a headless caller), or ``None`` when every
        stream completed, plus the turn's response-metadata record.

        The record is handed back rather than left to be read off a persisted
        segment: a turn that ends on a tool call persists no segment after it,
        and one that ends before writing any text persists none at all, so the
        room is not a place where "how did that turn end" can always be asked.

        A stream a segment's delivery or a reentry pass started (``chained``)
        is read after the caller's, each in the order it joined, until none
        is left (RFC §8.3: a started response is read, never discarded). Its
        failure fires ON_ERROR like any stream's, but neither it nor its
        record is the caller's, as for a buffered answer to an answer. The
        context is rebuilt for each stream: a chained one answers events
        committed after the caller's read began.

        The reading is the room's delivery work for *cascade*: what the turns
        it advances send into the room, through their tools or a row's hooks,
        draws on its budget (RFC §9.5.1).
        """
        with delivering(room_id, cascade.budget):
            return await self._read_cascade_streams(
                cascade, room_id, response_events=response_events
            )

    async def _read_cascade_streams(
        self,
        cascade: DeliveryCascade,
        room_id: str,
        *,
        response_events: list[RoomEvent] | None,
    ) -> tuple[Exception | None, ResponseMetadata]:
        router = self._get_router()
        first_error: Exception | None = None
        record = ResponseMetadata()
        read = 0
        try:
            # Wait only here, off the lane and outside the room lock. Both
            # must stay available for the earlier answer to commit.
            for answered in cascade.preceding_releases:
                await answered.wait()
            while read < len(cascade.streams) and cascade.cancelled is None:
                sr = cascade.streams[read]
                if sr.chained and cascade.released_answer is not None:
                    # Only direct answers precede the hook's own answer.
                    # A chained turn can itself be queued behind that answer.
                    cascade.released_answer.set()
                read += 1
                if sr.chained and not await self._admit_chained_stream(sr, cascade, room_id):
                    continue
                sr_result = await self._read_stream(
                    router, sr, cascade, room_id, record, response_events=response_events
                )
                if sr.chained:
                    continue
                if sr_result and sr_result.error and first_error is None:
                    first_error = sr_result.error
                # Several streams answer one inbound only when several channels
                # replied; each writes under its own key, so merging keeps them
                # all rather than letting the last one win, and its end goes
                # under its channel in ``turns`` (RFC §6.4).
                merge_channel_record(record, sr.response_metadata or {})
                _add_turn(record, sr)
        finally:
            # A transport can stop reading between two yields (or fail while
            # rendering one). Async-for alone does not close its generator;
            # finalizers must run before the delivery handle reports cleanup.
            for sr in cascade.streams:
                await _aclose_stream(sr.stream)

        return first_error, record

    async def _read_stream(
        self,
        router: EventRouter,
        sr: StreamingResponse,
        cascade: DeliveryCascade,
        room_id: str,
        record: ResponseMetadata,
        *,
        response_events: list[RoomEvent] | None,
    ) -> _StreamingResult | None:
        """Read one stream of *cascade* on the room as it stands now, then
        close it; a read cancelled from outside tells *record* how the
        caller's turns ended.

        Closed once read, not with the cascade's other streams: a turn that
        waited its place in the room gives it up when what it said is written,
        and the next stream may be the same channel's next turn (RFC §6.4).
        A turn that waits its place is read on the room it starts in: its
        mute, its streaming targets and the history its answer is judged
        with are the room's then, not when it was asked.
        """
        try:
            await until_turn_starts(sr.stream)
            result = await self._handle_streaming_response(
                router,
                sr,
                room_id,
                cascade=cascade,
                response_events=response_events,
            )
        except asyncio.CancelledError:
            _record_cancelled_read(cascade, record, sr)
            raise
        await _aclose_stream(sr.stream)
        return result

    async def _stream_context(self, room_id: str, sr: StreamingResponse) -> RoomContext | None:
        """The room's context to read *sr* on, or ``None`` when the room whose
        delivery set started it is gone: deleted, or created again under its
        id (RFC §13.5). The stream is then closed unread, nothing of it
        generated nor written, and its caller's result stands (§13.6)."""
        try:
            context = await self._build_context(room_id)
        except RoomNotFoundError:
            context = None
        if context is not None and (
            _unless_created_again(context.room, sr.room_created_at) is not None
        ):
            return context
        logger.warning(
            "The room of %s's stream is gone: it is closed unread",
            sr.source_channel_id,
            extra={"room_id": room_id, "channel_id": sr.source_channel_id},
        )
        return None

    async def _admit_chained_stream(
        self, sr: StreamingResponse, cascade: DeliveryCascade, room_id: str
    ) -> bool:
        """Whether a chained stream is read, within the cascade's reentry budget.

        Past the budget it is closed unread, so nothing is generated, and its
        BLOCKED record keeps the trace a buffered answer past the budget
        leaves.
        """
        if cascade.consume_reentry_budget():
            return True
        await _aclose_stream(sr.stream)
        await self._store_past_reentry_cap(
            room_id,
            unanswered(sr.trigger_event, sr.source_channel_id, sr.source_channel_type),
            room_created_at=sr.room_created_at,
        )
        return False


def _record_cancelled_read(
    cascade: DeliveryCascade, record: ResponseMetadata, sr: StreamingResponse
) -> None:
    """Tell a caller whose read was cancelled from outside how its turns
    ended and what they wrote, as a stopped read does (RFC §6.4, §6.7): the
    streams it read before, then the one the cancel cut. Nothing is returned
    past the cancel, so the cascade carries them to the caller's result."""
    merge_caller_record(cascade.response_metadata, record)
    if not sr.chained:
        merge_channel_record(cascade.response_metadata, sr.response_metadata or {})
        _add_turn(cascade.response_metadata, sr)


def _add_turn(record: MutableMapping[str, Any], sr: StreamingResponse) -> None:
    """Put how *sr*'s turn ended under its channel in *record*'s ``turns``."""
    add_turn_entry(record, sr.source_channel_id, stream_turn_entry(sr))
