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
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from roomkit import RoomKit
from roomkit.models.delivery import InboundMessage
from roomkit.sources import BaseSourceProvider, EmitCallback, SourceHealth, SourceStatus
from tests.conformance._calls import read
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

    @property
    def name(self) -> str:
        return self._channel_id

    async def start(self, emit: EmitCallback) -> None:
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
            await self._harness.spawn(_emit_each(messages, emit))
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


async def _emit_each(messages: list[Mapping[str, Any]], emit: EmitCallback) -> None:
    """Emit each message in order through the kit's callback, each awaited."""
    for message in messages:
        await emit(read(lambda message=message: InboundMessage.model_validate(message)))


async def attach_source(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> None:
    """Attach the scripted source *spec* describes to *kit*, for its channel."""
    options: dict[str, Any] = {"auto_restart": bool(spec.get("auto_restart", False))}
    if "restart_delay_ms" in spec:
        options["restart_delay"] = spec["restart_delay_ms"] / 1000
    if "max_restart_attempts" in spec:
        options["max_restart_attempts"] = spec["max_restart_attempts"]
    await kit.attach_source(spec["channel_id"], ScriptedSource(spec, harness), **options)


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


SOURCE_CALLS = {
    "source_health": _source_health,
    "attach_source": _attach_source,
    "detach_source": _detach_source,
}
SOURCE_ARGUMENTS = {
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
}
# A start reaction's members: a reaction's, and what it does once they ran.
SOURCE_START_REACTION = {"when", "repeat", "spawn", "gate", "do", *_START_ONLY}
