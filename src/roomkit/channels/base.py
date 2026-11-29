"""Abstract base class for channels."""

from __future__ import annotations

import asyncio
import inspect
import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable
from typing import TYPE_CHECKING, Any

from roomkit.core.exceptions import RoomNotFoundError
from roomkit.core.task_utils import log_task_exception
from roomkit.models.channel import (
    ChannelBinding,
    ChannelCapabilities,
    ChannelDeclaration,
    ChannelOutput,
)
from roomkit.models.context import RoomContext
from roomkit.models.delivery import InboundMessage
from roomkit.models.enums import (
    ChannelCategory,
    ChannelDirection,
    ChannelMediaType,
    ChannelType,
)
from roomkit.models.event import RoomEvent, TextContent
from roomkit.models.streaming import LoopEndMarker, ThinkingDeltaMarker, UsageMarker

if TYPE_CHECKING:
    from roomkit.core.framework import RoomKit
    from roomkit.models.trace import ProtocolTrace
    from roomkit.voice.base import VoiceSession
    from roomkit.voice.realtime.injection import VoiceInjectionResult

# Callback type for protocol trace observers
TraceCallback = Callable[["ProtocolTrace"], Any]

_trace_logger = logging.getLogger("roomkit.trace")


def _safe_invoke(cb: TraceCallback, trace: ProtocolTrace) -> None:
    """Invoke a trace callback, scheduling coroutines as tasks; one returned
    where no loop runs is closed, never left unawaited."""
    try:
        result = cb(trace)
        if inspect.iscoroutine(result):
            try:
                task = asyncio.get_running_loop().create_task(result)
            except RuntimeError:
                result.close()
            else:
                task.add_done_callback(log_task_exception)
    except Exception:
        _trace_logger.exception("Trace callback error")


class RealtimeModelHost(ABC):
    """A channel whose realtime model's sessions take text injected into them.

    A proactive instruction meant for the model, a background result handed
    back included, is injected into one of its sessions with the ``system``
    intent (RFC §23.3 step 8), never published as the channel's own words.
    A realtime voice channel (audio-video included) and a conference with a
    realtime model plugged in are such channels; inheriting is the opt-in.
    """

    @property
    def realtime_model_plugged(self) -> bool:
        """Whether a realtime model is plugged in now, so its sessions take text."""
        return True

    @abstractmethod
    def get_room_sessions(self, room_id: str) -> list[VoiceSession]:
        """The model's sessions in *room_id*."""

    @abstractmethod
    async def inject_text(
        self,
        session: VoiceSession,
        text: str,
        *,
        role: str = "user",
        silent: bool = False,
        start_audio_stream: bool = False,
        chain_depth: int = 0,
    ) -> VoiceInjectionResult | None:
        """Inject *text* into *session* with the intent *role* (RFC §12.4).

        Not sent (``not_sent``, ``realtime_session_gone``) when *session* is
        not one the host holds or the provider ended it. A host replaces a
        copy of a runtime mark in *text* before its provider takes it
        (:func:`~roomkit.channels._realtime_host_hooks.injected_text`, RFC
        §6.4): what comes this way (an instruction, a worker's hand-back) may
        quote others.
        """

    @abstractmethod
    async def wait_idle(
        self, room_id: str, timeout: float = 15.0, *, session_ids: list[str] | None = None
    ) -> None:
        """Wait until the model's sessions in *room_id* are idle (RFC §22.2):
        no answer in flight and nobody heard speaking. ``session_ids``
        restricts the wait to those sessions; raises ``TimeoutError``."""


def hosts_realtime_model(channel: object) -> bool:
    """Whether *channel* hosts a realtime model whose sessions take text now."""
    return isinstance(channel, RealtimeModelHost) and channel.realtime_model_plugged


class FrameworkAwareChannel(ABC):
    """A channel that is handed the framework it is registered with.

    Session-based channels — voice, realtime voice, video, conference — route
    inbound media and fire hooks themselves, which needs a reference back to the
    :class:`~roomkit.core.framework.RoomKit` instance.  Registration passes it to
    every channel that inherits this class, and only to those.

    Inheriting is the opt-in, and the framework needs no edit to serve a channel
    that declares it.  It is also what makes the selection safe — a channel that
    merely happens to own a method named ``set_framework`` is not called with an
    argument it never expected, and a subclass whose override does not match the
    signature below is a type error.

    Example::

        class MyChannel(FrameworkAwareChannel, Channel):
            def set_framework(self, framework: RoomKit) -> None:
                self._framework = framework
    """

    @abstractmethod
    def set_framework(self, framework: RoomKit) -> None:
        """Receive the framework this channel was registered with."""


async def _check_room_scope(
    framework: RoomKit | None, room_id: str, organization_id: str | None
) -> None:
    """Refuse a room the caller's organization does not see (RFC §17.2).

    The read a channel's own door into a room's media makes before it admits
    anyone: a realtime session start, a conference mint. Unscoped, nothing is
    read. A channel no framework registered has no room to read, so a scoped
    call on it is refused as not found.

    Raises:
        RoomNotFoundError: *organization_id* is set and the room is missing,
            another organization's, or unreadable without a framework.
    """
    if organization_id is None:
        return
    if framework is None:
        raise RoomNotFoundError(f"Room {room_id} not found")
    await framework.get_room(room_id, organization_id=organization_id)


class Channel(ABC):
    """Base class for all channels."""

    channel_type: ChannelType
    category: ChannelCategory = ChannelCategory.TRANSPORT
    direction: ChannelDirection = ChannelDirection.BIDIRECTIONAL

    sender_is_participant: bool = False
    """Whether this channel's ``sender_id`` is a room ``Participant.id``.

    An identity resolver maps an *address* — a number, an email, a handle — to
    an Identity.  Most channels carry one: what arrives on ``sender_id`` is how
    the sender is reachable, and who that is remains to be looked up.  A channel
    that sets this declares the opposite: its senders are named by the room
    itself, so there is no address to look up and identity resolution (RFC §11)
    is skipped for its messages.

    Declaring it wrongly is not a small mistake: a channel that does carry
    addresses would stop resolving them, and every sender would stay
    unidentified.
    """

    _filters_own_context: bool = False
    """Whether the channel's turns filter the room for themselves (RFC §7.5
    rule 8), as the built-in AI and ACP channels do: the kit then hands their
    ``on_event`` the context whole, from which they also read what the filter
    leaves out (the AI channel a voice channel's cut records, RFC §6.4; the
    ACP channel's context contributor, the host's, the room). Any other
    channel's turn is handed the room as it may know it."""

    def __init__(self, channel_id: str) -> None:
        self.channel_id = channel_id
        self._provider: Any = None
        self._trace_callbacks: list[tuple[TraceCallback, frozenset[str] | None]] = []
        self._trace_framework_handler: TraceCallback | None = None

    # -------------------------------------------------------------------------
    # Protocol trace
    # -------------------------------------------------------------------------

    @property
    def trace_enabled(self) -> bool:
        """Whether any trace observers are registered."""
        return bool(self._trace_callbacks) or self._trace_framework_handler is not None

    def on_trace(
        self,
        callback: TraceCallback,
        *,
        protocols: list[str] | None = None,
    ) -> None:
        """Register a protocol trace observer.

        Args:
            callback: Called with each :class:`ProtocolTrace`.  May be sync
                or async (coroutines are scheduled as tasks).
            protocols: Optional allowlist of protocol names (e.g.
                ``["sip"]``).  ``None`` means all protocols.
        """
        self._trace_callbacks.append((callback, frozenset(protocols) if protocols else None))

    def emit_trace(self, trace: ProtocolTrace) -> None:
        """Emit a protocol trace to all registered observers."""
        for cb, protocols in self._trace_callbacks:
            if protocols is None or trace.protocol in protocols:
                _safe_invoke(cb, trace)
        if self._trace_framework_handler is not None:
            _safe_invoke(self._trace_framework_handler, trace)

    def resolve_trace_room(self, session_id: str | None) -> str | None:
        """Resolve a room ID for a trace with the given session.

        Override in session-based channels (voice, realtime voice) to
        map session IDs to room IDs.  Returns ``None`` by default.
        """
        return None

    @property
    def provider_name(self) -> str | None:
        """Provider or backend name for event attribution."""
        p = self._provider
        return p.name if p is not None and hasattr(p, "name") else None

    # -------------------------------------------------------------------------
    # Channel metadata
    # -------------------------------------------------------------------------

    @property
    def info(self) -> dict[str, Any]:
        """Return channel metadata. Override in subclasses."""
        return {}

    @property
    def active_turns(self) -> int:
        """How many turns this channel is running right now.

        What a caller retiring the object needs to know: a channel taken out
        of the registry (displaced by a rebuild, or removed with the thing it
        served) may still be answering for a turn that captured it, and
        ``close`` on an intelligence channel ends that turn rather than
        waiting for it — an ACP channel cancels it on both sides of the wire,
        an AI channel cuts its calls. A channel that counts
        its turns answers here so the
        caller can wait until it is idle; one that does not count them
        answers 0 and is treated as idle.
        """
        return 0

    def normalize_address(self, address: str) -> str:
        """*address* in the one form this channel compares and stores it in.

        The framework reads every inbound sender through it before routing,
        and every address a host gives a binding or a member, so the same
        person is the same string wherever the room meets them (RFC §10.4).
        Unchanged by default; a channel addressed by phone number writes
        E.164 (``+15550000001``).
        """
        return address

    @property
    def recipient_key(self) -> str | None:
        """The binding metadata key this channel's recipient is written under
        (RFC §5.7, Appendix A), when the recipient is a conversation's
        address: ``phone_number``, ``email_address``, ``telegram_chat_id``...

        Step 1 finds a sender by the value under it, as stored (§10.4), and
        every other read of a recipient falls back on it when
        :meth:`recipient_address` answers None. None on a channel that
        delivers to a destination of its own (a WebSocket's connections, a
        webhook's URL, a voice session), whose recipient names no one: the
        default.
        """
        return None

    def recipient_address(self, binding: ChannelBinding) -> str | None:
        """The correspondent's address *binding* delivers to, normalized; None if none.

        On a channel whose replies go to the address the correspondent writes
        from, or to a chat (whose id is its conversation's address), a
        binding's recipient names its conversation as much as its
        ``participant_id`` does: the router admits no one else through it.
        None on any other channel (a webhook URL names no one). Routing takes
        this answer first; when it is None, a value under
        :attr:`recipient_key` still names the conversation. A channel that
        overrides it must also send there from its ``deliver``: routing does
        not change where that sends, and ``TransportChannel.deliver`` sends
        to the key.
        """
        return None

    def recipient_metadata(self, address: str) -> dict[str, str]:
        """The binding metadata that makes *address* this channel's recipient.

        The framework records an inbound sender as a binding's correspondent
        (RFC §10.4); on a channel whose replies go to the address the sender
        writes from (a phone number, an email address), the same address is
        where its replies go, and this is how the framework writes it where
        the channel reads it. Any other channel (an intelligence channel, a
        WebSocket, a webhook, a group chat) records nothing.
        """
        return {}

    def conversation_address(self, message: InboundMessage) -> str:
        """The address naming the conversation *message* belongs to (RFC §10.4).

        The sender's own by default. On a chat channel it is the chat the
        message was posted in: a private chat is its user's, a group chat
        the group's, which all its members share. The framework routes a
        message, records a binding's correspondent and admits a sender by
        it; the message's author stays the sender. Empty for a message with
        no address: on a channel whose replies go to a chat only, one that
        does not carry its chat (RFC §5.7).
        """
        return message.sender_id

    def reply_metadata(self, message: InboundMessage) -> dict[str, str]:
        """The binding metadata that makes a room reply where *message* came from.

        The sender's own address on a channel that replies to it
        (:meth:`recipient_metadata`), the chat or conversation the message
        was posted in on one that replies there (Telegram, Teams, Discord);
        nothing on a channel with no addressee of its own.
        """
        return {}

    @property
    def recent_events_window(self) -> int:
        """How many recent room events this channel reads per turn.

        Drives how many events the framework loads into ``RoomContext`` for a
        room. Transport-only channels (WebSocket, realtime voice) don't consume
        room history, so the default is 0; AI channels override it with their
        memory provider's window.
        """
        return 0

    @property
    def serializes_room_turns(self) -> bool:
        """Whether the room's owner runs this channel's turns in a room one
        after the other, in the order they were asked (RFC §6.4): a turn waits
        until the one before it is over, then reads the room as it stood when
        it was asked, plus what the channel wrote since. Such a channel answers
        through its stream. Here, whether it steers its room turns, which
        implies it: by default the turns run side by side. An ACP agent's
        channel orders its own, one prompt per session at a time.
        """
        return self.steers_room_turns

    @property
    def steers_room_turns(self) -> bool:
        """Whether a message for a room where this channel's turn runs is
        handed to that turn, which reads it at its next stop (between two
        rounds of tool calls, or once it has answered) rather than a turn of
        its own (RFC §6.4, §21.3). Such a channel serializes its room turns.
        False here.
        """
        return False

    @abstractmethod
    async def handle_inbound(self, message: InboundMessage, context: RoomContext) -> RoomEvent:
        """Process an inbound message into a RoomEvent."""

    @abstractmethod
    async def deliver(
        self, event: RoomEvent, binding: ChannelBinding, context: RoomContext
    ) -> ChannelOutput:
        """Deliver an event to this channel.

        *event* and *context* are snapshots others share (RFC §14.4): treat
        them as frozen; a change made in place reaches the room's store.
        """

    async def on_event(
        self, event: RoomEvent, binding: ChannelBinding, context: RoomContext
    ) -> ChannelOutput:
        """React to an event. Default: no-op for transport channels.

        An intelligence channel's turn is handed the room as the channel may
        know it (RFC §7.5 rule 8): a row the room refused and a row its
        visibility hides from the channel are not in ``context``, and a
        deleted message's text is withheld, as ``visible_events()`` reads
        them. The AI and ACP channels and their subclasses, which filter for
        themselves, are handed it whole. A hook reads the room whole.

        *event* and its context's history are records others share (RFC
        §10.6.1, §14.4), and so are the context's room, bindings and
        participants on a channel the owner calls itself: treat them all as
        frozen, since a change made in place reaches the room's store.
        """
        return ChannelOutput.empty()

    @property
    def supports_streaming_delivery(self) -> bool:
        """Whether this channel can accept streaming text delivery."""
        return False

    def supports_streaming_delivery_for(self, room_id: str) -> bool:
        """Whether this channel can stream *into a specific room*.

        Defaults to the channel-wide answer, which is right for a channel whose
        capability does not vary by room — a voice session, a terminal. A
        channel that holds per-room client connections overrides this, so a
        room whose clients cannot stream does not take the streaming path only
        to fall back at the end.
        """
        return self.supports_streaming_delivery

    async def deliver_stream(
        self,
        text_stream: AsyncIterator[
            str | ThinkingDeltaMarker | UsageMarker | RoomEvent | LoopEndMarker
        ],
        event: RoomEvent,
        binding: ChannelBinding,
        context: RoomContext,
    ) -> ChannelOutput:
        """Deliver a streaming text response to this channel.

        *text_stream* yields the response's text as it is written, a
        :class:`~roomkit.models.ThinkingDeltaMarker` for each chunk of the
        model's reasoning, a :class:`~roomkit.models.UsageMarker` after each
        generation (and one marked ``partial`` before it, the input a provider
        tells as its stream starts, which a channel that sums usage skips),
        and each row of the response once the store holds it (a
        text segment, a tool call's start or end), in order; then, last, a
        :class:`~roomkit.models.LoopEndMarker` saying how the turn's loop
        ended, before the response's failure when it fails (RFC §6.4), which
        an AI channel's response carries and a text-only one does not.

        *event* is the empty event the response is rendered under. Its
        ``metadata["follows_index"]`` names the last row the room held as the
        response's read began, so a channel places the text under way before
        its first word; each text row of the stream names the row it follows
        the same way (RFC §6.4).

        Default: accumulate text, deliver as complete event. A response that
        fails is not delivered again to the channel that streamed it (RFC
        §12.2 step 13s), so what was accumulated is delivered before the
        failure propagates.
        """
        chunks: list[str] = []
        try:
            async for chunk in text_stream:
                if isinstance(chunk, str):
                    chunks.append(chunk)
        except Exception:
            if "".join(chunks).strip():
                await self.deliver(_buffered(event, chunks), binding, context)
            raise
        return await self.deliver(_buffered(event, chunks), binding, context)

    async def deliver_cut(  # noqa: B027
        self,
        event: RoomEvent,
        row: RoomEvent | None,
        binding: ChannelBinding,
        context: RoomContext,
    ) -> None:
        """Take the end of a stream cut from outside while this channel read it.

        A delivery cancelled, a steering cut, a held task's cut or the kit's
        close cancels the channel's :meth:`deliver_stream` mid-stream. Once
        the text it was handed is stored, marked cancelled, the framework
        calls this with *event*, the event that stream was delivered under,
        and *row*, that stored row, or ``None`` when no row is the channel's
        (a blank text, a hook's refusal, a row kept out or narrowed away from
        it, or storing it failed). The row is not delivered to the channel
        otherwise: it was handed every token of it (RFC §12.2 step 13s). A
        channel the cut finds past its stream's end is not called.

        Default: nothing, as for a channel that rendered what it was handed
        (a voice already spoke it). A channel that must close what it opened
        for the stream overrides it.
        """

    async def connect_session(  # noqa: B027
        self,
        session: Any,
        room_id: str,
        binding: ChannelBinding,
    ) -> None:
        """Accept a long-lived session after inbound processing.

        Called by ``process_inbound`` when ``message.session`` is present
        and hooks did not block.  Override in session-based channels
        (voice, persistent WebSocket, etc.).  Default: no-op.
        """

    async def disconnect_session(  # noqa: B027
        self,
        session: Any,
        room_id: str,
    ) -> None:
        """Clean up a session on remote disconnect.

        Override in session-based channels to release resources.
        Default: no-op.
        """

    def update_binding(  # noqa: B027
        self,
        room_id: str,
        binding: ChannelBinding,
    ) -> None:
        """Notify the channel of a room's binding as stored.

        Called by the framework after ``mute()``, ``unmute()``,
        ``mute_output()``, ``unmute_output()`` or ``set_access()``, a call
        that changed nothing included (RFC §7.2): it sets a stale cached
        state right.  Override in session-based channels (voice, realtime
        voice) to update cached binding state used for audio gating.
        Default: no-op.
        """

    async def on_room_attached(  # noqa: B027
        self,
        room_id: str,
        binding: ChannelBinding,
    ) -> None:
        """Establish whatever the new binding claims exists.

        Awaited by ``attach_channel()`` after the binding is written and before
        anything has observed it — no system event, no hook.  This is where a
        channel does the outside-world work an attachment implies: a conference
        channel creates the SFU room here (RFC §12.10.4 step 1).

        Raising cancels the attachment.  The framework takes the binding back
        and re-raises, so the caller learns that the channel refused rather than
        receiving a binding to something that was never built.  Which is why
        this is not a hook: a lifecycle hook is observation, its errors are
        logged and never raised, and the room would go on believing it was
        attached.  Default: no-op.
        """

    async def on_room_event(self, room_id: str, event: RoomEvent) -> None:  # noqa: B027
        """Take *event*, committed in *room_id*, as a message the channel's
        memory is handed without a turn (a discussion's, RFC §19.7.5 rule 3).
        Default: no-op."""

    async def on_room_detached(  # noqa: B027
        self,
        room_id: str,
    ) -> None:
        """Take down what :meth:`on_room_attached` established.

        Awaited by ``detach_channel()`` before the ``ON_CHANNEL_DETACHED``
        hooks, so an integrator's handler runs after the channel has finished
        letting go rather than alongside it.

        Nothing is rolled back if this raises — the binding is already gone and
        the detach already announced — but the error reaches the caller instead
        of disappearing into a log.  Default: no-op.

        An intelligence channel is attached and detached through the turn
        backend (RFC §10.6.3): its executor calls these two, and logs what
        they raise, which no longer reaches the caller.  It also calls
        ``on_room_detached`` to drop a room's state a turn elsewhere made
        stale (RFC §10.6.2), so it lets go of everything kept for the room.
        """

    async def channel_call(self, room_id: str, verb: str, arguments: dict[str, Any]) -> Any:
        """Run one of the channel's per-room verbs for *room_id* (RFC §10.6.3).

        What ``kit.channel_call(channel_id, room_id, verb, **arguments)``
        reaches, on the executor holding the room's state: an ACP agent's
        ``set_config_option``.  The result must be data JSON carries.  A
        channel documents its verbs.  Default: none, every verb raises
        ``ValueError``.
        """
        raise ValueError(f"Channel {self.channel_id!r} has no per-room verb {verb!r}")

    def room_state(self, room_id: str) -> dict[str, Any]:
        """What the channel keeps for *room_id* that belongs to the room (RFC
        §6.4): the owner stores it with the room when a channel call changes
        it, so the room's next executor finds it.  JSON data.  Default:
        nothing.
        """
        return {}

    def restore_room_state(self, room_id: str, state: dict[str, Any]) -> None:  # noqa: B027
        """Take back what the room keeps for the channel (*state*, as
        :meth:`room_state` gave it), before a turn or a channel call for
        *room_id*.  A channel holding its own copy keeps it.  Default: no-op.
        """

    def capabilities(self) -> ChannelCapabilities:
        """Return channel capabilities."""
        return ChannelCapabilities(media_types=[ChannelMediaType.TEXT])

    def declaration(self) -> ChannelDeclaration:
        """What the room's owner knows of this channel without its object
        (RFC §10.6.2): its kind, what it can do, the history it reads."""
        return ChannelDeclaration(
            channel_id=self.channel_id,
            channel_type=self.channel_type,
            category=self.category,
            capabilities=self.capabilities(),
            takes_owner_tools=False,
            recent_events_window=self.recent_events_window,
            serializes_room_turns=self.serializes_room_turns,
            steers_room_turns=self.steers_room_turns,
        )

    async def close(self) -> None:
        """Close the channel and its provider."""
        if self._provider is not None:
            await self._provider.close()

    @staticmethod
    def extract_text(event: RoomEvent) -> str:
        """Extract plain text from an event's content."""
        if isinstance(event.content, TextContent):
            return event.content.body
        return ""


def _buffered(event: RoomEvent, chunks: list[str]) -> RoomEvent:
    """*event* carrying the text a buffered stream accumulated; none when it
    is blank, which says nothing, as the room holds no row of it (RFC §6.4)."""
    text = "".join(chunks)
    return event.model_copy(update={"content": TextContent(body=text if text.strip() else "")})
