"""WebSocket channel implementation."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator, Callable, Coroutine
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel

from roomkit.channels.base import Channel
from roomkit.models.channel import ChannelBinding, ChannelCapabilities, ChannelOutput
from roomkit.models.context import RoomContext
from roomkit.models.delivery import InboundMessage
from roomkit.models.enums import ChannelMediaType, ChannelType
from roomkit.models.event import EventSource, RoomEvent, TextContent

logger = logging.getLogger("roomkit.channels.websocket")

SendFn = Callable[[str, RoomEvent], Coroutine[Any, Any, None]]


# -- Streaming protocol models ------------------------------------------------


class StreamStart(BaseModel):
    """Sent when a streaming response begins."""

    type: Literal["stream_start"] = "stream_start"
    room_id: str
    stream_id: str
    source: EventSource


class StreamChunk(BaseModel):
    """Sent for each text delta during streaming."""

    type: Literal["stream_chunk"] = "stream_chunk"
    room_id: str
    stream_id: str
    delta: str
    text: str


class StreamEnd(BaseModel):
    """Sent when a streaming response completes."""

    type: Literal["stream_end"] = "stream_end"
    room_id: str
    stream_id: str
    event: RoomEvent


class StreamError(BaseModel):
    """Sent when a streaming response fails."""

    type: Literal["stream_error"] = "stream_error"
    room_id: str
    stream_id: str
    error: str


StreamMessage = StreamStart | StreamChunk | StreamEnd | StreamError

StreamSendFn = Callable[[str, StreamMessage], Coroutine[Any, Any, None]]


@dataclass(frozen=True)
class _CutStream:
    """A stream cut from outside, kept until :meth:`WebSocketChannel.deliver_cut`
    ends it: the connections it started with, and whether it handed rows."""

    room_id: str
    stream_id: str
    streaming_conns: list[tuple[str, StreamSendFn, object]]
    room_conns: list[tuple[str, SendFn, object]]
    handed: bool


class WebSocketChannel(Channel):
    """WebSocket transport channel with connection registry."""

    channel_type = ChannelType.WEBSOCKET

    _MAX_CONSECUTIVE_ERRORS = 3

    def __init__(self, channel_id: str, *, send_timeout: float = 5.0) -> None:
        """Args:
        channel_id: Channel identifier.
        send_timeout: Seconds a single send may take before the connection is
            treated as failing. Broadcast runs under the room lock and is
            unbounded by design (RFC §10.1), so an unbounded send would let one
            unresponsive socket freeze the room.
        """
        super().__init__(channel_id)
        self._send_timeout = send_timeout
        self._connections: dict[str, SendFn] = {}
        self._stream_send_fns: dict[str, StreamSendFn] = {}
        self._error_counts: dict[str, int] = {}
        # Which rooms each connection is subscribed to, and the reverse index
        # used on the delivery path. A connection receives a room's events only
        # if it appears here for that room — the channel never broadcasts to
        # every socket it happens to hold.
        self._connection_rooms: dict[str, set[str]] = {}
        self._room_connections: dict[str, set[str]] = {}
        # The organization each connection was registered for (RFC §17.2);
        # an unscoped connection has no entry. The registry reads no room, so
        # the room's organization is matched at delivery.
        self._organization_of: dict[str, str] = {}
        # One token per registration of an id: a stream sends to an id only
        # while it holds the token the stream started with, whatever send
        # function a registration again passes (one shared by every socket
        # included).
        self._registrations: dict[str, object] = {}
        # The streams cut from outside, by the event each was delivered
        # under, until the framework hands each its end (deliver_cut).
        self._cut_streams: dict[str, _CutStream] = {}

    @property
    def info(self) -> dict[str, Any]:
        return {
            "connection_count": len(self._connections),
            "room_count": len(self._room_connections),
        }

    def capabilities(self) -> ChannelCapabilities:
        return ChannelCapabilities(
            media_types=[
                ChannelMediaType.TEXT,
                ChannelMediaType.RICH,
                ChannelMediaType.MEDIA,
                ChannelMediaType.AUDIO,
                ChannelMediaType.VIDEO,
                ChannelMediaType.LOCATION,
            ],
            supports_typing=True,
            supports_read_receipts=True,
            supports_reactions=True,
            supports_edit=True,
            supports_delete=True,
            supports_threading=True,
            supports_rich_text=True,
            supports_media=True,
            # The audio and video its media types list (RFC Appendix A.8).
            supports_audio=True,
            supports_video=True,
            supports_buttons=True,
            supports_cards=True,
            supports_quick_replies=True,
        )

    def register_connection(
        self,
        connection_id: str,
        send_fn: SendFn,
        *,
        room_id: str,
        stream_send_fn: StreamSendFn | None = None,
        organization_id: str | None = None,
    ) -> None:
        """Register a WebSocket connection and subscribe it to a room.

        Connection ids are one namespace for every organization: the host
        server generates them (a UUID per socket), never takes one a client
        chose. A scoped registration of an id another organization holds is
        refused, which tells that the id is taken, as a room id is (RFC
        §14.3); an id a client cannot choose tells nothing.

        Args:
            connection_id: Unique connection identifier, generated by the
                host server.
            send_fn: Callback for delivering complete events.
            room_id: The room this connection is for. Required: a channel
                instance can be attached to several rooms, and without this the
                channel has no way to tell which of its sockets belongs to the
                room it is delivering — it would have to send everything to
                everyone. Use :meth:`subscribe` to add further rooms to the
                same connection.
            stream_send_fn: Optional callback for delivering streaming messages.
                When provided, this connection receives progressive text delivery
                via the ``stream_start``/``stream_chunk``/``stream_end`` protocol.
            organization_id: The organization the connection acts for (RFC
                §17.2). The call reads no room: the connection is registered
                for the organization, and a room of another organization, or
                of none, delivers nothing to it, whatever rooms it is
                subscribed to. Only that organization's calls, and unscoped
                ones, subscribe it, unsubscribe it or register it again.
                Unset, the connection receives its rooms' events whatever
                their organization, as before; registering an id again
                unscoped replaces it whoever registered it. A registration
                that changes the organization of an id still known, to none
                included, drops the rooms the id was subscribed to; one for
                the same organization keeps them. A registration again is a
                new one: a stream under way sends it nothing
                (:meth:`deliver_stream`).

        Raises:
            ValueError: *organization_id* is set and *connection_id* is
                registered for another organization, or unscoped; nothing
                changes.
        """
        if organization_id is not None and connection_id in self._connections:
            self._refuse_another(connection_id, organization_id)
        if self._organization_of.get(connection_id) != organization_id:
            # What the id followed belonged to its old scope (RFC §17.2).
            for subscribed in self.rooms_for(connection_id):
                self.unsubscribe(connection_id, subscribed)
        self._connections[connection_id] = send_fn
        self._registrations[connection_id] = object()
        if stream_send_fn is not None:
            self._stream_send_fns[connection_id] = stream_send_fn
        else:
            self._stream_send_fns.pop(connection_id, None)
        self._error_counts.pop(connection_id, None)
        if organization_id is None:
            self._organization_of.pop(connection_id, None)
        else:
            self._organization_of[connection_id] = organization_id
        self._add_subscription(connection_id, room_id)

    def subscribe(
        self, connection_id: str, room_id: str, *, organization_id: str | None = None
    ) -> None:
        """Also deliver *room_id*'s events to an existing connection.

        For the client that holds several conversations open on one socket.

        *organization_id* is the organization the caller acts for (RFC
        §17.2): only a connection registered for it is subscribed. A
        subscription never changes the connection's organization, so a room
        of another organization, or of none, still delivers nothing to a
        connection registered for one. Unset, the subscription is made
        whoever registered the connection, as before.

        Raises:
            ValueError: *organization_id* is set and the connection is not
                registered for it; nothing changes.
        """
        if organization_id is not None:
            self._refuse_another(connection_id, organization_id)
        self._add_subscription(connection_id, room_id)

    def _add_subscription(self, connection_id: str, room_id: str) -> None:
        self._connection_rooms.setdefault(connection_id, set()).add(room_id)
        self._room_connections.setdefault(room_id, set()).add(connection_id)

    def _refuse_another(self, connection_id: str, organization_id: str) -> None:
        """Refuse a connection that is not registered for *organization_id*
        (RFC §17.2): another organization's, an unscoped one, or none, all
        refused alike, so the refusal does not say whose the id is."""
        if (
            connection_id not in self._connections
            or self._organization_of.get(connection_id) != organization_id
        ):
            raise ValueError(f"No connection {connection_id} for organization {organization_id}")

    def unsubscribe(
        self, connection_id: str, room_id: str, *, organization_id: str | None = None
    ) -> None:
        """Stop delivering *room_id*'s events to a connection.

        *organization_id* is the organization the caller acts for (RFC
        §17.2): only a connection registered for it is unsubscribed. Unset,
        the subscription is removed whoever registered the connection, as
        before.

        Raises:
            ValueError: *organization_id* is set and the connection is not
                registered for it; nothing changes.
        """
        if organization_id is not None:
            self._refuse_another(connection_id, organization_id)
        rooms = self._connection_rooms.get(connection_id)
        if rooms is not None:
            rooms.discard(room_id)
            if not rooms:
                self._connection_rooms.pop(connection_id, None)
        conns = self._room_connections.get(room_id)
        if conns is not None:
            conns.discard(connection_id)
            if not conns:
                self._room_connections.pop(room_id, None)

    def rooms_for(self, connection_id: str) -> set[str]:
        """Rooms a connection currently receives."""
        return set(self._connection_rooms.get(connection_id, ()))

    def unregister_connection(
        self, connection_id: str, *, organization_id: str | None = None
    ) -> None:
        """Unregister a WebSocket connection and drop its subscriptions.

        *organization_id* is the organization the caller acts for (RFC
        §17.2): only a connection registered for it is unregistered. Unset,
        the connection is unregistered whoever registered it, and an unknown
        id is a no-op, as before.

        Raises:
            ValueError: *organization_id* is set and the connection is not
                registered for it; nothing changes.
        """
        if organization_id is not None:
            self._refuse_another(connection_id, organization_id)
        self._connections.pop(connection_id, None)
        self._registrations.pop(connection_id, None)
        self._stream_send_fns.pop(connection_id, None)
        self._error_counts.pop(connection_id, None)
        self._organization_of.pop(connection_id, None)
        for room_id in self.rooms_for(connection_id):
            self.unsubscribe(connection_id, room_id)

    def _connections_in(
        self, room_id: str, organization_id: str | None
    ) -> list[tuple[str, SendFn]]:
        """Live connections subscribed to *room_id*, a room of
        *organization_id*, as (id, send_fn) pairs: none registered for
        another organization (RFC §17.2)."""
        return [
            (conn_id, self._connections[conn_id])
            for conn_id in sorted(self._room_connections.get(room_id, ()))
            if conn_id in self._connections and self._reaches(conn_id, organization_id)
        ]

    def _reaches(self, conn_id: str, organization_id: str | None) -> bool:
        """Whether *conn_id* receives a room of *organization_id*: an
        unscoped connection receives any (RFC §17.2)."""
        registered_for = self._organization_of.get(conn_id)
        return registered_for is None or registered_for == organization_id

    def _streaming_connections_in(self, room_id: str) -> list[str]:
        """Ids of connections in *room_id* that speak the streaming protocol."""
        return [
            conn_id
            for conn_id in sorted(self._room_connections.get(room_id, ()))
            if conn_id in self._stream_send_fns
        ]

    @property
    def connection_count(self) -> int:
        return len(self._connections)

    @property
    def supports_streaming_delivery(self) -> bool:
        """Whether any connected client supports streaming text delivery."""
        return bool(self._stream_send_fns)

    def supports_streaming_delivery_for(self, room_id: str) -> bool:
        """Whether any client *in this room* speaks the streaming protocol.

        The channel-wide property answers for every socket the channel holds,
        which is the wrong question once connections are scoped: a room whose
        clients are all non-streaming would otherwise take the streaming path
        and fall back at the end, having set up a stream nobody reads.
        """
        return bool(self._streaming_connections_in(room_id))

    async def handle_inbound(self, message: InboundMessage, context: RoomContext) -> RoomEvent:
        return RoomEvent(
            room_id=context.room.id,
            type=message.event_type,
            source=EventSource(
                channel_id=self.channel_id,
                channel_type=self.channel_type,
                participant_id=message.sender_id,
                provider=self.provider_name,
                # RFC §5.2 — carried whenever the caller supplied one.
                raw_payload=message.raw_payload,
                provider_message_id=message.provider_message_id,
            ),
            content=message.content,
            idempotency_key=message.idempotency_key,
            metadata=message.metadata,
        )

    async def _send_one(
        self, conn_id: str, send_fn: SendFn, event: RoomEvent, token: object
    ) -> None:
        """Send to one connection, bounded in time and never raising.

        The timeout is the point. A socket that is closed raises and is
        evicted after a few tries, but one that is merely gone — a dropped
        connection the kernel has not noticed, a client that stopped reading —
        just never returns from ``send``. Waiting on it here holds the room
        lock, because broadcast runs inside it and, unlike the pre-commit
        phase, is deliberately unbounded (RFC §10.1). One dead socket would
        stop the whole room from accepting anything.

        Sent only while *conn_id* holds the registration *token* names, as
        the send starts; a failure of a registration gone counts against
        none (RFC §17.2).
        """
        if self._registrations.get(conn_id) is not token:
            return
        try:
            await asyncio.wait_for(send_fn(conn_id, event), timeout=self._send_timeout)
            if self._registrations.get(conn_id) is token:
                self._error_counts.pop(conn_id, None)
        except TimeoutError:
            logger.warning(
                "WebSocket send to %s timed out after %.1fs", conn_id, self._send_timeout
            )
            self._handle_send_error(conn_id, token)
        except Exception:
            self._handle_send_error(conn_id, token)

    async def deliver(
        self, event: RoomEvent, binding: ChannelBinding, context: RoomContext
    ) -> ChannelOutput:
        # Only this room's connections. The binding names the room being
        # delivered; sending to every socket the channel holds would put one
        # room's messages into another's client.
        #
        # Concurrently, so one slow client delays only itself: sequentially,
        # every connection waited for the ones before it.
        organization_id = context.room.organization_id
        await asyncio.gather(
            *(
                self._send_one(conn_id, send_fn, event, self._registrations.get(conn_id))
                for conn_id, send_fn in self._connections_in(binding.room_id, organization_id)
            )
        )
        return ChannelOutput.empty()

    async def deliver_stream(
        self,
        text_stream: AsyncIterator[Any],
        event: RoomEvent,
        binding: ChannelBinding,
        context: RoomContext,
    ) -> ChannelOutput:
        """Deliver a streaming response with interleaved events to clients.

        The stream yields ``str`` for text deltas and ``RoomEvent`` for
        persisted events (text segments, tool calls). Streaming-capable
        connections receive:

        - ``stream_start`` — streaming begins
        - ``stream_chunk`` — text delta (drives the live bubble)
        - ``event`` — persisted event (tool call, text segment)
        - ``stream_end`` — streaming complete; its event carries no text, the
          rows having reached the connection inline (``_segmented`` in its
          metadata) or none having been handed (RFC Appendix A.8)

        Non-streaming connections receive the persisted events the stream
        hands via the regular ``send_fn``, each once, and nothing more: no
        end event, not even for a stream that hands none (its rows blocked,
        kept out or narrowed away, or no text at all) (RFC Appendix A.8).

        A stream cut from outside ends later, once its text is stored: the
        framework then calls :meth:`deliver_cut`, which sends the end (RFC
        §12.2 step 13s). Cancelled by a caller of its own, the stream waits
        for that call.

        A stream sends only to the registrations present when it started,
        checked as each send starts: an id unregistered, evicted or
        registered again since, for any organization or the same one (a
        reconnection), gets nothing more of it, ``stream_end`` included. A
        new registration never saw the stream's start (RFC §17.2).
        """
        stream_id = uuid.uuid4().hex
        room_id = event.room_id
        source = event.source

        # Every fan-out below is scoped to the room being delivered, not to
        # every socket the channel holds, and to the registrations it started
        # with: each send goes to the function captured here, and to none once
        # its id is unregistered or registered again, for another
        # organization included (RFC §17.2).
        organization_id = context.room.organization_id
        room_conns = [
            (conn_id, send_fn, self._registrations.get(conn_id))
            for conn_id, send_fn in self._connections_in(binding.room_id, organization_id)
        ]
        streaming_conns = [
            (conn_id, self._stream_send_fns[conn_id], self._registrations.get(conn_id))
            for conn_id in self._streaming_connections_in(binding.room_id)
            if self._reaches(conn_id, organization_id)
        ]

        logger.debug(
            "deliver_stream: channel=%s, room=%s, stream=%s, streaming_conns=%d, room_conns=%d",
            self.channel_id,
            binding.room_id,
            stream_id[:8],
            len(streaming_conns),
            len(room_conns),
        )

        # Send stream_start to this room's streaming connections
        start_msg = StreamStart(room_id=room_id, stream_id=stream_id, source=source)

        # Stream: text deltas as stream_chunk, RoomEvents as event messages
        running_text = ""
        segment_events: list[RoomEvent] = []
        try:
            await self._fan_out_stream(streaming_conns, start_msg)
            async for delta in text_stream:
                if isinstance(delta, str):
                    running_text += delta
                    chunk_msg = StreamChunk(
                        room_id=room_id,
                        stream_id=stream_id,
                        delta=delta,
                        text=running_text,
                    )
                    await self._fan_out_stream(streaming_conns, chunk_msg)
                elif isinstance(delta, RoomEvent):
                    # Deliver persisted event inline during streaming
                    segment_events.append(delta)
                    await asyncio.gather(
                        *(
                            self._send_one(conn_id, send_fn, delta, token)
                            for conn_id, send_fn, token in room_conns
                        )
                    )
        except asyncio.CancelledError:
            # Cut from outside: its end comes once the cut text is stored.
            self._cut_streams[event.id] = _CutStream(
                room_id, stream_id, streaming_conns, room_conns, handed=bool(segment_events)
            )
            raise
        except Exception as exc:
            error_msg = StreamError(room_id=room_id, stream_id=stream_id, error=str(exc))
            await self._fan_out_stream(streaming_conns, error_msg)
            raise

        # Send stream_end to streaming connections. The others read the rows
        # the stream handed, and nothing of a row it did not hand (RMK-994)
        final_event = _end_event(event, handed=bool(segment_events))
        end_msg = StreamEnd(room_id=room_id, stream_id=stream_id, event=final_event)
        await self._fan_out_stream(streaming_conns, end_msg)

        return ChannelOutput.empty()

    async def deliver_cut(
        self,
        event: RoomEvent,
        row: RoomEvent | None,
        binding: ChannelBinding,
        context: RoomContext,
    ) -> None:
        """End a stream cut from outside with what the room holds of it.

        Its streaming connections read ``stream_end`` carrying *row*, the cut
        text's stored row, marked cancelled; the others read *row* as a row
        the stream hands. Without a row (a blank text, refused, kept out or
        narrowed away), ``stream_end`` carries no text and the others read
        nothing (RFC §12.2 step 13s, Appendix A.8). Each send goes to the
        registrations the stream started with (RFC §17.2).
        """
        cut = self._cut_streams.pop(event.id, None)
        if cut is None:
            return
        streaming = {conn_id for conn_id, _, _ in cut.streaming_conns}
        if row is not None:
            await asyncio.gather(
                *(
                    self._send_one(conn_id, send_fn, row, token)
                    for conn_id, send_fn, token in cut.room_conns
                    if conn_id not in streaming
                )
            )
        final_event = row if row is not None else _end_event(event, handed=cut.handed)
        end_msg = StreamEnd(room_id=cut.room_id, stream_id=cut.stream_id, event=final_event)
        await self._fan_out_stream(cut.streaming_conns, end_msg)

    async def _fan_out_stream(
        self, conns: list[tuple[str, StreamSendFn, object]], msg: StreamMessage
    ) -> None:
        """Send one streaming message to every connection at once, each through
        the function the stream started with, while its id still holds the
        registration the stream started with.

        Ordering across deltas is preserved because each fan-out is awaited
        before the next delta is produced; within a delta the connections are
        independent, so a slow one must not pace the others.
        """
        await asyncio.gather(
            *(
                self._send_stream_message(conn_id, stream_send_fn, msg, token)
                for conn_id, stream_send_fn, token in conns
            )
        )

    async def _send_stream_message(
        self, conn_id: str, stream_send_fn: StreamSendFn, msg: StreamMessage, token: object
    ) -> None:
        """Send a streaming protocol message, tracking errors."""
        if self._registrations.get(conn_id) is not token:
            return
        try:
            await asyncio.wait_for(stream_send_fn(conn_id, msg), timeout=self._send_timeout)
            if self._registrations.get(conn_id) is token:
                self._error_counts.pop(conn_id, None)
        except TimeoutError:
            logger.warning(
                "_send_stream_message: timed out for %s after %.1fs (msg type=%s)",
                conn_id,
                self._send_timeout,
                msg.type,
            )
            self._handle_send_error(conn_id, token)
        except Exception:
            logger.exception(
                "_send_stream_message: failed for %s (msg type=%s)", conn_id, msg.type
            )
            self._handle_send_error(conn_id, token)

    def _handle_send_error(self, conn_id: str, token: object) -> None:
        """Increment error count and remove connection after threshold."""
        if self._registrations.get(conn_id) is not token:
            return  # a registration that is gone: the id's new one is not its
        consecutive = self._error_counts.get(conn_id, 0) + 1
        self._error_counts[conn_id] = consecutive
        if consecutive >= self._MAX_CONSECUTIVE_ERRORS:
            logger.warning(
                "WebSocket connection %s removed after %d consecutive failures",
                conn_id,
                consecutive,
            )
            # Forgotten as unregister_connection() forgets it: an id
            # registered again starts with no room and no organization.
            self.unregister_connection(conn_id)
        else:
            logger.warning(
                "WebSocket send failed for connection %s (attempt %d/%d)",
                conn_id,
                consecutive,
                self._MAX_CONSECUTIVE_ERRORS,
            )


def _end_event(event: RoomEvent, *, handed: bool) -> RoomEvent:
    """The event ``stream_end`` carries: no text a handed row does not carry.
    The rows reached every connection inline (``_segmented`` says so), and a
    text no row was handed for (blocked, narrowed away, kept out, blank) is
    none the room holds, so the client drops its bubble (RFC Appendix A.8,
    RMK-1760)."""
    metadata = {**event.metadata, "_segmented": True} if handed else event.metadata
    return event.model_copy(update={"content": TextContent(body=""), "metadata": metadata})
