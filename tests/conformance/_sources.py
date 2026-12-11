"""Scripted sources attached to the kit (roomkit-specs ``conformance/README.md``,
"Setup": ``sources``; "Calls": ``source_health``, ``attach_source`` and
``detach_source``; "Expectations": ``sources`` and ``framework_events``).

A scripted source's ``start``, ``stop`` and ``healthcheck`` each run their
reaction: its start then reports itself connected (``connect``), emits its
messages (``emit``) and fails (``fail``), returns (``end``), or reads until
it is cut; its health check answers the source's health. Each call is
recorded, and its start's cut. A scripted source is named by its channel id.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from roomkit import RoomKit
from roomkit.models.delivery import InboundMessage
from roomkit.sources import (
    BaseSourceProvider,
    EmitCallback,
    SourceDelivery,
    SourceHealth,
    SourceStatus,
)
from tests.conformance._calls import dump, read
from tests.conformance._script import Reactions, ScriptedFailureError, perform

if TYPE_CHECKING:
    from tests.conformance._harness import Harness

# The framework events of an attached source (§6.5, §8.2), which name no room.
SOURCE_EVENTS = (
    "source_attached",
    "source_connected",
    "source_detached",
    "source_disconnected",
    "source_error",
    "source_exhausted",
    "source_decision_failed",
)

# What a start reaction does once its actions ran (README, ``sources``).
_START_ONLY = ("connect", "emit", "fail", "end")


class ScriptedSource(BaseSourceProvider):
    """A source on the source interface (RFC §6.5) whose calls follow the
    scenario's reactions. It tells the kit its status as a source on the
    implementation's base source class does (``_set_status``)."""

    def __init__(self, spec: Mapping[str, Any], harness: Harness) -> None:
        super().__init__()
        self._channel_id: str = spec["channel_id"]
        self._harness = harness
        self._start = Reactions(spec.get("start"))
        self._stop = Reactions(spec.get("stop"))
        self._healthcheck = Reactions(spec.get("healthcheck"))
        self._delivers = "delivery" in spec or "decide" in spec

    @property
    def name(self) -> str:
        return self._channel_id

    async def start(self, emit: EmitCallback) -> None:
        self._harness.source_callbacks[self._channel_id] = emit
        self._harness.record_source(self._channel_id, "start")
        try:
            reaction = self._start.pick({})
            if reaction is not None:
                await self._run(reaction, emit)
                if reaction.get("end"):
                    return  # the source's end: its start returns on its own
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self._harness.record_source(self._channel_id, "cut")
            raise

    async def _run(self, reaction: Mapping[str, Any], emit: EmitCallback) -> None:
        """A start reaction: its spawn, gate and actions, then it connects,
        emits each of its messages, each awaited, and fails."""
        actions = {key: value for key, value in reaction.items() if key not in _START_ONLY}
        await perform(self._harness, actions, {})
        if reaction.get("connect"):
            self._set_status(SourceStatus.CONNECTED)
        if messages := reaction.get("emit"):
            # On a task the idle wait waits for: what the source emits is
            # the kit's work (README, "Waiting for the kit to go idle").
            recorded = (
                (lambda outcome: self._harness.record_source_emit(self._channel_id, outcome))
                if self._delivers
                else None
            )
            await self._harness.spawn(_emit_each(messages, emit, recorded))
        if (failure := reaction.get("fail")) is not None:
            raise ScriptedFailureError(failure)

    async def stop(self) -> None:
        self._harness.record_source(self._channel_id, "stop")
        await self._react(self._stop)
        await super().stop()

    async def healthcheck(self) -> SourceHealth:
        self._harness.record_source(self._channel_id, "healthcheck")
        await self._react(self._healthcheck)
        return await super().healthcheck()

    async def _react(self, reactions: Reactions) -> None:
        reaction = reactions.pick({})
        if reaction is not None:
            await perform(self._harness, reaction, {})


async def _emit_each(
    messages: list[Mapping[str, Any]], emit: EmitCallback, recorded: Callable[[Any], None] | None
) -> None:
    """Emit each message in order through the kit's callback, each awaited;
    the outcome each answered, for a source attached with a delivery."""
    for message in messages:
        outcome = await emit(read(lambda message=message: InboundMessage.model_validate(message)))
        if recorded is not None:
            recorded(dump(outcome))


async def attach_source(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> None:
    """Attach the scripted source *spec* describes to *kit*, for its channel."""
    options: dict[str, Any] = {"auto_restart": bool(spec.get("auto_restart", False))}
    if "restart_delay_ms" in spec:
        options["restart_delay"] = spec["restart_delay_ms"] / 1000
    if "max_restart_attempts" in spec:
        options["max_restart_attempts"] = spec["max_restart_attempts"]
    if "delivery" in spec:
        options["delivery"] = _source_delivery(harness, spec["delivery"])
    elif "decide" in spec:
        options["delivery"] = _scripted_decision(harness, spec["decide"])
    await kit.attach_source(spec["channel_id"], ScriptedSource(spec, harness), **options)


def _source_delivery(harness: Harness, spec: Mapping[str, Any]) -> SourceDelivery:
    """A SourceDelivery as the scenario writes it (README, ``sources``): a
    name a ``realtime.start`` gave standing for its session's id."""
    fields = dict(spec)
    if fields.get("session_id") is not None:
        fields["session_id"] = harness.realtime_session_id(fields["session_id"])
    return read(lambda: SourceDelivery(**fields))


def _scripted_decision(
    harness: Harness, items: list[Mapping[str, Any] | None]
) -> Callable[[InboundMessage], SourceDelivery | None]:
    """The integrator's decision the scenario scripts: each message answered
    with the next item, a delivery, ``None``, or ``{raises}`` raised."""
    answers = iter(items)

    def decide(message: InboundMessage) -> SourceDelivery | None:
        item = next(answers)
        if item is None:
            return None
        if "raises" in item:
            raise ScriptedFailureError(item["raises"])
        return _source_delivery(harness, item)

    return decide


async def attach_sources(kit: RoomKit, harness: Harness, specs: list[Mapping[str, Any]]) -> None:
    """Attach each scripted source of the setup to *kit*."""
    for spec in specs:
        await attach_source(kit, harness, spec)


async def _source_health(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    health = await kit.source_health(spec["channel_id"])
    return None if health is None else str(health.status)


async def _attach_source(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> None:
    await attach_source(kit, harness, spec["source"])


async def _detach_source(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> None:
    await kit.detach_source(spec["channel_id"])


async def _source_emit(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    emit = harness.source_callbacks[spec["channel_id"]]
    return dump(await emit(read(lambda: InboundMessage.model_validate(spec["message"]))))


SOURCE_CALLS = {
    "source.emit": _source_emit,
    "source_health": _source_health,
    "attach_source": _attach_source,
    "detach_source": _detach_source,
}
SOURCE_ARGUMENTS = {
    "source.emit": {"channel_id", "message"},
    "source_health": {"channel_id"},
    "attach_source": {"source"},
    "detach_source": {"channel_id"},
}
SCRIPTED_SOURCE = {
    "channel_id",
    "auto_restart",
    "restart_delay_ms",
    "max_restart_attempts",
    "start",
    "stop",
    "healthcheck",
    "delivery",
    "decide",
}
# A start reaction's members: a reaction's, and what it does once they ran.
SOURCE_START_REACTION = {"when", "repeat", "spawn", "gate", "do", *_START_ONLY}
