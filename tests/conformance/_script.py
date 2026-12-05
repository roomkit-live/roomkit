"""The scripted parts of a scenario: gates, reactions, channels and hooks.

roomkit-specs ``conformance/README.md`` ("Scripted channels", "Scripted
hooks") defines what each does; this module builds them on the Python core.
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from roomkit import TransportChannel
from roomkit.channels.base import Channel
from roomkit.core.exceptions import ProviderDeliveryError
from roomkit.core.inbound_router import InboundRoomRouter
from roomkit.models import LoopEndMarker, ThinkingDeltaMarker, UsageMarker
from roomkit.models.channel import ChannelBinding, ChannelCapabilities, ChannelOutput
from roomkit.models.context import RoomContext
from roomkit.models.delivery import InboundMessage, ProviderResult
from roomkit.models.enums import ChannelCategory, ChannelDirection, ChannelType, EventDirection
from roomkit.models.event import EventSource, RoomEvent
from roomkit.models.hook import HookResult, InjectedEvent
from roomkit.models.identity import Identity
from roomkit.models.participant import Participant
from roomkit.models.pending_input import PendingInputEvent
from roomkit.models.task import Observation, Task
from roomkit.models.tool_call import AIGenerationEvent, ToolCallEvent, ToolRoundEvent
from roomkit.models.vision_event import VisionEvent
from roomkit.speaking import SpeakDecisionEvent
from roomkit.tools import current_response_metadata
from roomkit.video.events import BridgeVideoEvent
from roomkit.voice.events import BridgeAudioEvent, TranscriptionEvent
from tests.conformance._agent import patched_tool_call
from tests.conformance._ai_hooks import patched_generation, patched_tool_round
from tests.conformance._routing import router_hook
from tests.conformance._speaking import patched_decision
from tests.conformance._turn_errors import failure as turn_failure
from tests.conformance._video import patched_video_event
from tests.conformance._voice_bridge import patched_bridge_audio

if TYPE_CHECKING:
    from roomkit.models.framework_event import FrameworkEvent
    from tests.conformance._harness import Harness

# How long a step waits for a call to reach a gate before the scenario fails.
GATE_BOUND_S = 5.0

# The payload and the context of the scripted hook whose actions run, which
# ``sender_verification`` reads (identity verification, §11.7.3).
HOOKED: ContextVar[tuple[Any, RoomContext] | None] = ContextVar("hooked", default=None)


class ScriptedFailureError(Exception):
    """What a reaction's ``fail`` raises."""


# The built-in errors a reaction's ``raises`` names (README, Reactions).
RAISED_KINDS: dict[str, type[Exception]] = {"TimeoutError": TimeoutError}


class Gates:
    """Named gates: a call held at one waits until a step opens it."""

    def __init__(self) -> None:
        self._opened: dict[str, asyncio.Event] = {}
        self._reached: dict[str, asyncio.Event] = {}
        self._order: dict[str, int] = {}
        # How many times each gate was reached, held or signalled, and the
        # change a ``wait_for`` of a count waits for (README, ``times``).
        self._counts: dict[str, int] = {}
        self._counted = asyncio.Event()

    def _pair(self, name: str) -> tuple[asyncio.Event, asyncio.Event]:
        return (
            self._opened.setdefault(name, asyncio.Event()),
            self._reached.setdefault(name, asyncio.Event()),
        )

    async def hold(self, name: str) -> None:
        opened, _ = self._pair(name)
        self.reach(name)
        await opened.wait()

    def reach(self, name: str) -> None:
        """Says a call reached the gate, holding nothing there."""
        self._order.setdefault(name, len(self._order))
        self._counts[name] = self._counts.get(name, 0) + 1
        self._counted.set()
        self._pair(name)[1].set()

    def reached_after(self, name: str, earlier: str) -> bool:
        return earlier in self._order and self._order[earlier] < self._order[name]

    async def wait_for(self, name: str, times: int = 1) -> None:
        _, reached = self._pair(name)
        await asyncio.wait_for(reached.wait(), GATE_BOUND_S)
        if times > 1:
            await asyncio.wait_for(self._reached_times(name, times), GATE_BOUND_S)

    async def _reached_times(self, name: str, times: int) -> None:
        while self._counts.get(name, 0) < times:
            self._counted.clear()
            await self._counted.wait()

    def open(self, name: str) -> None:
        opened, _ = self._pair(name)
        opened.set()


class Reactions:
    """A list of reactions, each used once unless it repeats."""

    def __init__(self, reactions: list[dict[str, Any]] | None) -> None:
        self._items = list(reactions or [])
        self._used: set[int] = set()

    def pick(self, subject: Mapping[str, Any]) -> dict[str, Any] | None:
        for position, reaction in enumerate(self._items):
            if position in self._used or not _holds(reaction.get("when"), subject):
                continue
            if not reaction.get("repeat"):
                self._used.add(position)
            return reaction
        return None


def _holds(condition: Mapping[str, Any] | None, subject: Mapping[str, Any]) -> bool:
    return all(subject.get(key) == value for key, value in (condition or {}).items())


def event_subject(event: Any, room_id: str) -> dict[str, Any]:
    """What a reaction's ``when`` reads of the call's event."""
    if not isinstance(event, RoomEvent):
        return {"room_id": room_id}
    return {
        "room_id": room_id,
        "text": getattr(event.content, "body", None),
        "type": str(event.type),
        "source_channel_id": event.source.channel_id,
        "chain_depth": event.chain_depth,
    }


def message_subject(message: InboundMessage, room_id: str) -> dict[str, Any]:
    return {
        "room_id": room_id,
        "text": getattr(message.content, "body", None),
        "type": str(message.event_type),
        "source_channel_id": message.channel_id,
        "chain_depth": message.chain_depth,
    }


async def perform(harness: Harness, reaction: Mapping[str, Any], scope: Mapping[str, str]) -> None:
    """Start the reaction's task, hold at its gate, wait its delay, run its actions, leave
    those for after the turn to work it began, then raise its failure. Cut, it
    makes its ``on_cut`` actions as its cleanup, then ends cut."""
    try:
        await _perform(harness, reaction, scope)
    except asyncio.CancelledError:
        for action in reaction.get("on_cut", []):
            await harness.run_action(action, scope)
        raise


async def _perform(
    harness: Harness, reaction: Mapping[str, Any], scope: Mapping[str, str]
) -> None:
    if (spawn := reaction.get("spawn")) is not None:
        harness.spawn(perform(harness, spawn, scope))
    if (gate := reaction.get("gate")) is not None:
        await harness.gates.hold(gate)
    if delay := reaction.get("delay_ms"):
        await asyncio.sleep(delay / 1000)
    for action in reaction.get("do", []):
        await harness.run_action(action, scope)
    if held := reaction.get("holds_cpu_ms"):
        _hold_cpu(held / 1000)
    if (gate := reaction.get("after_do_gate")) is not None:
        await harness.gates.hold(gate)
    if (later := reaction.get("after_turn")) is not None:
        harness.leave_after_turn(later, scope)
    if (message := reaction.get("fail")) is not None:
        raise ScriptedFailureError(message)
    if (raised := reaction.get("raises")) is not None:
        error = RAISED_KINDS[raised["kind"]](raised["message"])
        if "retryable" in raised:
            # As an integrator's or a provider's own error class says whether
            # it may be retried (README, Reactions).
            error.retryable = raised["retryable"]
        raise error
    if (refusal := reaction.get("refuse")) is not None:
        raise ProviderDeliveryError(
            ProviderResult(
                success=False,
                provider_message_id=refusal.get("provider_message_id"),
                error=refusal.get("error"),
                metadata={key: refusal[key] for key in ("code", "retryable") if key in refusal},
            )
        )


def _hold_cpu(seconds: float) -> None:
    """Keep the calling thread busy for *seconds*, yielding nothing to its
    event loop meanwhile, as a turn busy with its CPU does (RFC §10.6.8)."""
    until = time.perf_counter() + seconds
    while time.perf_counter() < until:
        pass


def _now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def complete_event(
    template: Mapping[str, Any], room_id: str, source: Mapping[str, Any]
) -> RoomEvent:
    """A RoomEvent from a scenario's template, its missing required members filled."""
    data = {"id": uuid4().hex, "room_id": room_id, "type": "message", "created_at": _now()}
    data.update(template)
    data["source"] = {**source, **template.get("source", {})}
    return RoomEvent.model_validate(data)


def set_unchecked(records: Mapping[str, Any], unchecked: Mapping[str, Any] | None) -> None:
    """Set each of a step's ``unchecked`` values on the built record it
    names, past its model's check, as an integrator's assignment after
    construction sets them (README, "Calls on the store"): only channel
    data members."""
    for name, members in (unchecked or {}).items():
        channel_data = records[name].channel_data
        for member, value in members["channel_data"].items():
            setattr(channel_data, member, value)


def complete_participant(template: Mapping[str, Any], room_id: str) -> Participant:
    return Participant.model_validate({"room_id": room_id, "joined_at": _now(), **template})


def complete_task(template: Mapping[str, Any], room_id: str) -> Task:
    return Task.model_validate(
        {"id": uuid4().hex, "room_id": room_id, "created_at": _now(), **template}
    )


def complete_observation(
    template: Mapping[str, Any], room_id: str, channel_id: str
) -> Observation:
    return Observation.model_validate(
        {
            "id": uuid4().hex,
            "room_id": room_id,
            "channel_id": channel_id,
            "created_at": _now(),
            **template,
        }
    )


def parsed_event(event: RoomEvent, patch: Mapping[str, Any]) -> RoomEvent:
    """*event* with a parse reaction's ``parsed`` patch: its members replace
    the event's, those of its ``source`` the event's source's."""
    data = event.model_dump(mode="json")
    patched = {**data, **patch, "source": {**data["source"], **patch.get("source", {})}}
    return RoomEvent.model_validate(patched)


SYSTEM_SOURCE = {"channel_id": "system", "channel_type": "system", "direction": "inbound"}


def addressed_transport(
    spec: Mapping[str, Any], channel_type: ChannelType
) -> TransportChannel | None:
    """The implementation's transport channel of a scripted channel's type,
    whose address methods the channel answers with (README, ``addressing``):
    its type's addressing, with the ``country_code`` the scenario declares;
    ``None`` for a channel without ``addressing``.

    Raises:
        ValueError: the implementation refuses the country code, which
            refuses the channel (``invalid_argument``).
    """
    addressing = spec.get("addressing")
    if addressing is None:
        return None
    return TransportChannel(spec["id"], channel_type, country_code=addressing.get("country_code"))


class ScriptedChannel(Channel):
    """A channel whose parse, turn and delivery follow the scenario's reactions."""

    def __init__(
        self,
        spec: Mapping[str, Any],
        harness: Harness,
        transport: TransportChannel | None = None,
    ) -> None:
        super().__init__(spec["id"])
        self.channel_type = ChannelType(spec["type"])
        default = "intelligence" if spec["type"] == "ai" else "transport"
        self.category = ChannelCategory(spec.get("category", default))
        self.direction = ChannelDirection(spec.get("direction", "bidirectional"))
        self._capabilities = ChannelCapabilities.model_validate(spec.get("capabilities", {}))
        self._recipient_key = spec.get("recipient_key")
        self._harness = harness
        self._parse = Reactions(spec.get("parse"))
        self._on_event = Reactions(spec.get("on_event"))
        self._deliver = Reactions(spec.get("deliver"))
        self._streams = bool(spec.get("streams", False))
        self._reads_usage = bool(spec.get("reads_usage", False))
        self._reads_loop_end = bool(spec.get("reads_loop_end", False))
        self._streams_in = spec.get("streams_in")
        self._deliver_stream = Reactions(spec.get("deliver_stream"))
        self._default_reader = bool(spec.get("default_deliver_stream", False))
        self._deliver_cut = Reactions(spec.get("deliver_cut"))
        self._steers = bool(spec.get("steers_room_turns", False))
        self._serializes = bool(spec.get("serializes_room_turns", False))
        self._on_room_attached = Reactions(spec.get("on_room_attached"))
        self._on_room_detached = Reactions(spec.get("on_room_detached"))
        self._close = Reactions(spec.get("close"))
        self._binding_update = spec.get("update_binding")
        self._addresses = spec.get("addresses")
        self._transport = transport
        self._recent_events_window = int(spec.get("recent_events_window", 0))
        self._verbs: Mapping[str, Mapping[str, Any]] = spec.get("verbs", {})
        self._kept: dict[str, dict[str, Any]] = {}
        if "sender_is_participant" in spec:
            # Declared on the class by a real channel; per scenario here.
            self.sender_is_participant = bool(spec["sender_is_participant"])

    def capabilities(self) -> ChannelCapabilities:
        return self._capabilities

    @property
    def recipient_key(self) -> str | None:
        if self._transport is not None:
            return self._transport.recipient_key
        return self._recipient_key

    @property
    def recent_events_window(self) -> int:
        return self._recent_events_window

    # What the implementation's transport channel of its type answers, with
    # ``addressing``; what the scenario's ``addresses`` says the channel's
    # own address methods answer; the defaults without either.

    def normalize_address(self, address: str) -> str:
        if self._transport is not None:
            return self._transport.normalize_address(address)
        if self._addresses is None:
            return super().normalize_address(address)
        return self._addresses.get("normalizes", {}).get(address, address)

    def conversation_address(self, message: InboundMessage) -> str:
        if self._transport is not None:
            return self._transport.conversation_address(message)
        key = (self._addresses or {}).get("conversation_key")
        chat = message.metadata.get(key) if key is not None else None
        if isinstance(chat, str) and chat.strip():
            return chat
        return super().conversation_address(message)

    def reply_metadata(self, message: InboundMessage) -> dict[str, str]:
        if self._transport is not None:
            return self._transport.reply_metadata(message)
        if self._addresses is None or self._recipient_key is None:
            return super().reply_metadata(message)
        return {self._recipient_key: self.conversation_address(message)}

    def recipient_metadata(self, address: str) -> dict[str, str]:
        if self._transport is not None:
            return self._transport.recipient_metadata(address)
        if self._addresses is None or self._recipient_key is None:
            return super().recipient_metadata(address)
        return {self._recipient_key: address}

    def recipient_address(self, binding: ChannelBinding) -> str | None:
        if self._transport is not None:
            return self._transport.recipient_address(binding)
        if self._addresses is None or self._recipient_key is None:
            return super().recipient_address(binding)
        key = self._addresses.get("recipient_at", self._recipient_key)
        held = binding.metadata.get(key)
        return self.normalize_address(held) if isinstance(held, str) and held.strip() else None

    def supports_streaming_delivery_for(self, room_id: str) -> bool:
        if self._streams_in is None:
            return super().supports_streaming_delivery_for(room_id)
        # Asked whatever the channel declares (README, `streams_in`).
        return room_id in self._streams_in

    async def handle_inbound(self, message: InboundMessage, context: RoomContext) -> RoomEvent:
        room_id = context.room.id
        self._harness.record_context(room_id, self.channel_id, "parse", context)
        reaction = self._parse.pick(message_subject(message, room_id)) or {}
        await perform(self._harness, reaction, {"room": room_id})
        event = RoomEvent(
            room_id=room_id,
            type=message.event_type,
            source=EventSource(
                channel_id=self.channel_id,
                channel_type=self.channel_type,
                direction=EventDirection.INBOUND,
                participant_id=message.sender_id or None,
                external_id=message.external_id,
                raw_payload=message.raw_payload,
                provider_message_id=message.provider_message_id,
            ),
            content=message.content,
            idempotency_key=message.idempotency_key,
            metadata=message.metadata,
        )
        if (patch := reaction.get("parsed")) is not None:
            event = parsed_event(event, await self._harness.resolve(patch, {"room": room_id}))
        # What its wire put past the model's check (README, ``unchecked``).
        set_unchecked({"event": event}, reaction.get("unchecked"))
        return event

    async def deliver(
        self, event: RoomEvent, binding: ChannelBinding, context: RoomContext
    ) -> ChannelOutput:
        self._harness.record("deliveries", event.room_id, self.channel_id, event)
        self._harness.record_context(event.room_id, self.channel_id, "deliver", context)
        return await self._react(self._deliver, event, respond=False)

    @property
    def supports_streaming_delivery(self) -> bool:
        return self._streams

    @property
    def steers_room_turns(self) -> bool:
        return self._steers

    @property
    def serializes_room_turns(self) -> bool:
        # Declared with steers_room_turns (README, `steers_room_turns`).
        return self._serializes

    async def deliver_stream(
        self,
        text_stream: AsyncIterator[Any],
        event: RoomEvent,
        binding: ChannelBinding,
        context: RoomContext,
    ) -> ChannelOutput:
        """Reads the stream it is handed, recording each delta and row, until
        its end, or until the delta its reaction's ``stop_after`` names, or
        the row its ``stop_after_rows`` counts; with ``default_deliver_stream``,
        the implementation's default reads it instead."""
        if self._default_reader:
            return await super().deliver_stream(text_stream, event, binding, context)
        room_id = binding.room_id
        reaction = self._deliver_stream.pick({"room_id": room_id}) or {}
        await perform(self._harness, {**reaction, "fail": None}, {"room": room_id})
        stop_after = reaction.get("stop_after")
        rows_left = reaction.get("stop_after_rows")
        try:
            async for item in text_stream:
                if isinstance(item, str):
                    self._harness.record_streamed(room_id, self.channel_id, {"text": item})
                    if item == stop_after:
                        break
                    if item == reaction.get("hold_after"):
                        hold = {"gate": reaction["hold_gate"]}
                        await perform(self._harness, hold, {"room": room_id})
                elif isinstance(item, ThinkingDeltaMarker):
                    thinking = {"thinking": item.thinking}
                    self._harness.record_streamed(room_id, self.channel_id, thinking)
                    if item.thinking == stop_after:
                        break
                elif isinstance(item, UsageMarker):
                    if self._reads_usage:
                        told = {
                            "usage": item.usage,
                            "partial": item.partial,
                            "model": item.model,
                            "provider": item.provider,
                        }
                        self._harness.record_streamed(room_id, self.channel_id, told)
                elif isinstance(item, LoopEndMarker):
                    if self._reads_loop_end:
                        ended = {"reason": item.reason, "rounds": item.rounds, "usage": item.usage}
                        self._harness.record_streamed(
                            room_id, self.channel_id, {"loop_end": ended}
                        )
                elif isinstance(item, RoomEvent):
                    row = {"row": item.model_dump(mode="json")}
                    self._harness.record_streamed(room_id, self.channel_id, row)
                    abandon = reaction.get("close_while_reading")
                    if abandon is not None and item.type == "tool_call_start":
                        pending = asyncio.ensure_future(anext(text_stream))
                        try:
                            await self._harness.gates.wait_for(abandon["running"])
                            if pending.done():
                                raise AssertionError("tool read finished before its gate opened")
                        finally:
                            pending.cancel()
                            await asyncio.gather(pending, return_exceptions=True)
                            close = getattr(text_stream, "aclose", None)
                            if close is None:
                                raise AssertionError("the target's stream cannot be closed")
                            await close()
                        self._harness.gates.reach(abandon["closed"])
                        break
                    if rows_left is not None:
                        rows_left -= 1
                        if rows_left == 0:
                            break
        except Exception:
            self._harness.record_streamed(room_id, self.channel_id, {"failed": True})
            raise
        if (message := reaction.get("fail")) is not None:
            raise ScriptedFailureError(message)
        return self._side_effects(reaction.get("output", {}), room_id)

    async def deliver_cut(
        self,
        event: RoomEvent,
        row: RoomEvent | None,
        binding: ChannelBinding,
        context: RoomContext,
    ) -> None:
        """Records the end of a stream cut from outside, the row it is handed,
        then reacts (README, ``deliver_cut``)."""
        cut = {"cut": None if row is None else row.model_dump(mode="json")}
        self._harness.record_streamed(binding.room_id, self.channel_id, cut)
        reaction = self._deliver_cut.pick({"room_id": binding.room_id})
        if reaction is not None:
            await perform(self._harness, reaction, {"room": binding.room_id})

    async def connect_session(self, session: Any, room_id: str, binding: ChannelBinding) -> None:
        self._harness.record_room_callback(
            room_id,
            self.channel_id,
            "connect_session",
            binding,
            session={
                "id": session.id,
                "channel_id": session.channel_id,
                "room_id": session.room_id,
                "participant_id": session.participant_id,
                "metadata": dict(session.metadata),
            },
        )

    def update_binding(self, room_id: str, binding: ChannelBinding) -> None:
        """Record the synchronous callback when its fixture is enabled."""
        if self._binding_update is None:
            return
        self._harness.record_room_callback(room_id, self.channel_id, "update_binding", binding)
        if (failure := self._binding_update.get("fail")) is not None:
            raise ScriptedFailureError(failure)

    async def on_room_attached(self, room_id: str, binding: ChannelBinding) -> None:
        self._harness.record_room_callback(room_id, self.channel_id, "on_room_attached", binding)
        await self._room_callback(self._on_room_attached, room_id)

    async def on_room_detached(self, room_id: str) -> None:
        self._kept.pop(room_id, None)
        self._harness.record_room_callback(room_id, self.channel_id, "on_room_detached", None)
        await self._room_callback(self._on_room_detached, room_id)

    async def close(self) -> None:
        """Its close, recorded, then its reaction (README, ``close``)."""
        self._harness.record_channel_close(self.channel_id)
        reaction = self._close.pick({})
        if reaction is not None:
            await perform(self._harness, reaction, {})

    async def channel_call(self, room_id: str, verb: str, arguments: dict[str, Any]) -> Any:
        """What the scenario's ``verbs`` says *verb* does (README, ``verbs``);
        a verb it does not list is refused as the channel contract refuses it."""
        if verb not in self._verbs:
            return await super().channel_call(room_id, verb, arguments)
        spec = self._verbs[verb]
        if (gate := spec.get("gate")) is not None:
            await self._harness.gates.hold(gate)
        if spec.get("keeps"):
            self._kept.setdefault(room_id, {}).update(arguments)
        if spec.get("forgets"):
            self._kept.pop(room_id, None)
        for action in spec.get("do", []):
            await self._harness.run_action(action, {"room": room_id})
        if "raises_class" in spec:
            raise turn_failure(spec["raises_class"])
        if (failure := spec.get("fail")) is not None:
            raise ScriptedFailureError(failure)
        if spec.get("keeps") or spec.get("reads"):
            return dict(self._kept.get(room_id, {}))
        return spec.get("result")

    def room_state(self, room_id: str) -> dict[str, Any]:
        return dict(self._kept.get(room_id, {}))

    def restore_room_state(self, room_id: str, state: dict[str, Any]) -> None:
        if room_id not in self._kept and state:
            self._kept[room_id] = dict(state)

    async def _room_callback(self, reactions: Reactions, room_id: str) -> None:
        """A room callback's reaction: its gate, its actions, its failure."""
        reaction = reactions.pick({"room_id": room_id})
        if reaction is not None:
            await perform(self._harness, reaction, {"room": room_id})

    async def on_event(
        self, event: RoomEvent, binding: ChannelBinding, context: RoomContext
    ) -> ChannelOutput:
        if self.category is ChannelCategory.INTELLIGENCE:
            self._harness.record("turns", event.room_id, self.channel_id, event)
            self._harness.record_context(event.room_id, self.channel_id, "on_event", context)
        return await self._react(self._on_event, event, respond=True)

    async def _react(
        self, reactions: Reactions, event: RoomEvent, *, respond: bool
    ) -> ChannelOutput:
        reaction = reactions.pick(event_subject(event, event.room_id))
        if reaction is None:
            return ChannelOutput.empty()
        await perform(self._harness, reaction, {"room": event.room_id, "event": event.id})
        output = reaction.get("output", {})
        source = {
            "channel_id": self.channel_id,
            "channel_type": str(self.channel_type),
            "direction": "outbound",
        }
        responses = [
            complete_event(
                {"chain_depth": event.chain_depth + 1, **template}, event.room_id, source
            )
            for template in reaction.get("respond", [])
        ]
        # What it answered past the model's check (README, ``unchecked``).
        for response in responses:
            set_unchecked({"respond": response}, reaction.get("unchecked"))
        # A deliver's responses ride on its output and never answer the event
        # (README, ``respond``).
        return self._side_effects(output, event.room_id).model_copy(
            update={
                "responded": respond and output.get("responded", "respond" in reaction),
                "response_events": responses,
            }
        )

    def _side_effects(self, output: Mapping[str, Any], room_id: str) -> ChannelOutput:
        """The output a reaction's ``output`` gives: its tasks, observations
        and room metadata updates, completed for *room_id*, the record its
        turn writes, and the error the channel met, a ``RuntimeError`` of its
        message."""
        error = output.get("error")
        return ChannelOutput(
            tasks=[complete_task(t, room_id) for t in output.get("tasks", [])],
            observations=[
                complete_observation(o, room_id, self.channel_id)
                for o in output.get("observations", [])
            ],
            provider_result=(
                ProviderResult.model_validate(output["provider_result"])
                if output.get("provider_result") is not None
                else None
            ),
            metadata_updates=output.get("metadata_updates", {}),
            response_metadata=dict(output.get("response_metadata", {})),
            error=RuntimeError(error) if error is not None else None,
        )


class ScriptedRouter(InboundRoomRouter):
    """A router answering every routed message with one room, once held at
    its gate when it has one."""

    def __init__(self, room_id: str | None, harness: Harness, gate: str | None = None) -> None:
        self._room_id = room_id
        self._harness = harness
        self._gate = gate

    async def route(
        self,
        channel_id: str,
        channel_type: ChannelType,
        participant_id: str | None = None,
        channel_data: dict[str, Any] | None = None,
        *,
        organization_id: str | None = None,
        identity: Identity | None = None,
    ) -> str | None:
        self._harness.record_router_call(
            {
                "channel_id": channel_id,
                "channel_type": str(channel_type),
                "participant_id": participant_id,
                "channel_data": channel_data,
                "organization_id": organization_id,
                "identity_id": identity.id if identity is not None else None,
            }
        )
        if self._gate is not None:
            await self._harness.gates.hold(self._gate)
        return self._room_id


HookHandler = Callable[[Any, RoomContext], Awaitable[HookResult | None]]


def hook_handler(spec: Mapping[str, Any], harness: Harness) -> HookHandler:
    """The handler of a scripted hook: it records its call, then reacts; a
    conversation router's hook instead for a hook with a ``router``."""
    if "router" in spec:
        return router_hook(spec["router"], harness.observed.custom_conditions)
    _validate_invalid_returns(spec)
    reactions = Reactions(spec.get("reactions"))
    # A hook registered with no name records its calls under its label.
    name = spec["as"] if "as" in spec else spec["name"]

    async def handler(payload: Any, context: RoomContext) -> HookResult | None:
        room_id = context.room.id
        harness.record_hook(name, spec["trigger"], room_id, payload, context)
        reaction = reactions.pick(event_subject(payload, room_id))
        if reaction is None:
            return HookResult.allow()
        scope = {"room": room_id}
        if isinstance(payload, RoomEvent):
            scope["event"] = payload.id
        if isinstance(payload, PendingInputEvent):
            scope["request"] = payload.pending_id
        _write_record(reaction, payload)
        hooked = HOOKED.set((payload, context))
        try:
            await perform(harness, reaction, scope)
        finally:
            HOOKED.reset(hooked)
        resolved = dict(reaction)
        if "result" in reaction:
            resolved["result"] = await harness.resolve(reaction["result"], scope)
        return _scripted_hook_result(resolved, payload, room_id)

    return handler


def event_handler(
    spec: Mapping[str, Any], harness: Harness
) -> Callable[[FrameworkEvent], Awaitable[None]]:
    """The handler of a scripted framework-event handler (README,
    ``event_handlers``): it reacts to each event of its type, in the context
    the kit runs it in, registering a reaction's ``registers`` on the kit
    first."""
    reactions = Reactions(spec.get("reactions"))

    async def handler(event: FrameworkEvent) -> None:
        reaction = reactions.pick({"room_id": event.room_id})
        if reaction is None:
            return
        for registered in reaction.get("registers", []):
            harness.kit.on(registered["event"])(event_handler(registered, harness))
        scope = {"room": event.room_id} if event.room_id is not None else {}
        await perform(harness, reaction, scope)

    return handler


def _validate_invalid_returns(spec: Mapping[str, Any]) -> None:
    """Malformed templates fail registration, outside the hook's error boundary."""
    for reaction in spec.get("reactions", []):
        if "invalid_result" in reaction:
            _scripted_hook_result(reaction, None, "fixture")


def _scripted_hook_result(
    reaction: Mapping[str, Any], payload: Any, room_id: str
) -> HookResult | None:
    """Build a valid fixture before deliberately removing its result or payload."""
    if "invalid_result" not in reaction:
        result = hook_result(reaction.get("result"), payload, room_id)
        set_unchecked({"event": result.event}, reaction.get("unchecked"))
        return result
    invalid = reaction["invalid_result"]
    for member in ("tasks", "observations", "injected_events"):
        if member in invalid and not isinstance(invalid[member], list):
            raise ValueError(f"invalid_result.{member} must be an array")
    kind = invalid["kind"]
    if kind == "no_result":
        return None
    if kind != "missing_payload":
        raise ValueError(f"Unknown invalid hook result: {kind}")
    effects = {key: value for key, value in invalid.items() if key != "kind"}
    valid = hook_result({"action": "allow", **effects}, payload, room_id)
    return valid.model_copy(update={"action": "modify", "event": None})


def _write_record(reaction: Mapping[str, Any], payload: Any) -> None:
    """Writes a hook's ``writes_record`` on the turn's record: its context's on
    a generation, else the one the hook runs under, when there is one."""
    record = (
        payload.ai_context.response_metadata
        if isinstance(payload, AIGenerationEvent)
        else current_response_metadata()
    )
    if record is not None:
        record.update(reaction.get("writes_record", {}))


def hook_result(spec: Mapping[str, Any] | None, payload: Any, room_id: str) -> HookResult:
    """A HookResult from a scenario's, a modify's event read as a patch on the payload."""
    if spec is None:
        return HookResult.allow()
    data = dict(spec)
    if data.get("action") == "modify" and "event" in data and isinstance(payload, RoomEvent):
        patched = {**payload.model_dump(mode="json"), **data["event"]}
        data["event"] = RoomEvent.model_validate(patched)
    if data.get("action") == "modify" and "event" in data and isinstance(payload, ToolCallEvent):
        data["event"] = patched_tool_call(payload, data["event"])
    if data.get("action") == "modify" and "event" in data:
        if isinstance(payload, SpeakDecisionEvent):
            data["event"] = patched_decision(payload, data["event"])
        elif isinstance(payload, AIGenerationEvent):
            data["event"] = patched_generation(payload, data["event"])
        elif isinstance(payload, ToolRoundEvent):
            data["event"] = patched_tool_round(payload, data["event"])
        elif isinstance(payload, BridgeVideoEvent | VisionEvent):
            data["event"] = patched_video_event(payload, data["event"])
        elif isinstance(payload, BridgeAudioEvent):
            data["event"] = patched_bridge_audio(payload, data["event"])
        elif isinstance(payload, PendingInputEvent | TranscriptionEvent):
            data["event"] = dataclasses.replace(payload, **data["event"])
        elif isinstance(payload, str):
            # BEFORE_TTS's text, replaced as a transcription's words are.
            data["event"] = data["event"].get("text", payload)
    data["injected_events"] = [
        InjectedEvent(
            event=complete_event(item["event"], room_id, SYSTEM_SOURCE),
            target_channel_ids=item.get("target_channel_ids"),
        )
        for item in data.get("injected_events", [])
    ]
    data["tasks"] = [complete_task(t, room_id) for t in data.get("tasks", [])]
    data["observations"] = [
        complete_observation(o, room_id, "system") for o in data.get("observations", [])
    ]
    return HookResult.model_validate(data)
