"""Calls below the kit, which reads no room (RFC §9.1, §17.2): room hooks
registered on its hook engine or given to its own executor, an AI channel's
own steer (RFC §21.3) and a strategy's own install (RFC §19.7)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from pydantic import TypeAdapter

from roomkit import AIChannel, HookRegistration, RoomKit
from roomkit.models.enums import HookExecution, HookTrigger
from roomkit.models.steering import SteeringDirective
from tests.conformance._calls import Call, UnreadableError, read
from tests.conformance._script import hook_handler

if TYPE_CHECKING:
    from tests.conformance._harness import Harness


def _registration(harness: Harness, hook: Mapping[str, Any]) -> HookRegistration:
    """A room hook as ``add_room_hook`` takes it: no filter, the default timeout."""
    return HookRegistration(
        trigger=read(lambda: HookTrigger(hook["trigger"])),
        execution=read(lambda: HookExecution(hook.get("execution", "sync"))),
        fn=hook_handler(hook, harness),
        priority=hook.get("priority", 0),
        name=hook.get("name", ""),
        fail_closed=hook.get("fail_closed", False),
        needs_lock=hook.get("needs_lock", True),
    )


async def _on_engine(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> None:
    kit.hook_engine.add_room_hook(spec["room_id"], _registration(harness, spec["hook"]))


async def _given_to_executor(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> None:
    kit.turn_executor.hooks.add_owner_room_hook(
        spec["room_id"], _registration(harness, spec["hook"])
    )


_DIRECTIVE: TypeAdapter[SteeringDirective] = TypeAdapter(SteeringDirective)


async def _channel_steer(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> int:
    """The AI channel's own ``steer``, which names its loop, its room or its
    turn and reads no room (README, ``channel.steer``)."""
    channel = kit.get_channel(spec["channel_id"])
    if not isinstance(channel, AIChannel):
        raise UnreadableError(f"channel.steer needs an AI channel: {spec['channel_id']}")
    directive = read(lambda: _DIRECTIVE.validate_python(spec["directive"]))
    selectors = {key: spec[key] for key in ("loop_id", "room_id", "turn_id") if key in spec}
    return channel.steer(directive, **selectors)


async def _strategy_install(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> None:
    """The strategy's own ``install``, below the kit's ``install_strategy``
    (README, ``strategy.install``)."""
    await harness.strategy(spec["strategy"]).install(kit, spec["room_id"])


BELOW_KIT_CALLS: dict[str, Call] = {
    "hook_engine.add_room_hook": _on_engine,
    "kit_executor.add_owner_room_hook": _given_to_executor,
    "channel.steer": _channel_steer,
    "strategy.install": _strategy_install,
}
BELOW_KIT_ARGUMENTS = {
    "hook_engine.add_room_hook": {"room_id", "hook"},
    "kit_executor.add_owner_room_hook": {"room_id", "hook"},
    "channel.steer": {"channel_id", "directive", "loop_id", "room_id", "turn_id"},
    "strategy.install": {"room_id", "strategy"},
}
