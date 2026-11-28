"""Phases and routing (README, "Setup" and "Calls"; RFC §19.2, §19.4).

A hook with a ``router`` is a conversation router's hook: the
ConversationRouter built from it, its hook the hook's handler, recording no
call. ``save_conversation_state`` makes phase transitions from the state of
the room the store holds, then saves the state the last one leaves.
``default_router.route`` asks the default router over the kit's store.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from roomkit import DefaultInboundRoomRouter, RoomKit
from roomkit.models.context import RoomContext
from roomkit.models.enums import ChannelType
from roomkit.models.event import RoomEvent
from roomkit.models.identity import Identity
from roomkit.orchestration.router import ConversationRouter, RoutingConditions, RoutingRule
from roomkit.orchestration.state import (
    ConversationState,
    get_conversation_state,
    save_conversation_state,
)

if TYPE_CHECKING:
    from tests.conformance._calls import Call
    from tests.conformance._harness import Harness
    from tests.conformance._script import HookHandler

ROUTER = {"rules", "default_agent_id", "supervisor_id"}
ROUTING_RULE = {"agent_id", "priority", "conditions"}
CONDITIONS = {"phases", "channel_types", "intents", "source_channel_ids", "custom"}
CUSTOM = {"name", "answers"}
TRANSITION = {"to_phase", "to_agent", "reason", "metadata"}


Calls = dict[str, list[Any]]
"""Per scripted predicate of a router rule, the calls it was handed
(``expect.custom_conditions``)."""


def router_of(spec: Mapping[str, Any], calls: Calls | None = None) -> ConversationRouter:
    """The ConversationRouter a ``router`` member describes, its rules'
    scripted predicates recording into *calls*."""
    return ConversationRouter(
        rules=[_rule(rule, calls) for rule in spec.get("rules", [])],
        default_agent_id=spec.get("default_agent_id"),
        supervisor_id=spec.get("supervisor_id"),
    )


def router_hook(spec: Mapping[str, Any], calls: Calls | None = None) -> HookHandler:
    """The hook of the ConversationRouter a hook's ``router`` describes."""
    return router_of(spec, calls).as_hook()


def _rule(spec: Mapping[str, Any], calls: Calls | None) -> RoutingRule:
    conditions = spec["conditions"]
    sets: dict[str, Any] = {
        key: set(conditions[key])
        for key in ("phases", "intents", "source_channel_ids")
        if key in conditions
    }
    if "channel_types" in conditions:
        sets["channel_types"] = {ChannelType(value) for value in conditions["channel_types"]}
    if "custom" in conditions:
        sets["custom"] = _custom(conditions["custom"], calls)
    return RoutingRule(
        agent_id=spec["agent_id"],
        conditions=RoutingConditions(**sets),
        priority=spec.get("priority", 0),
    )


def _custom(
    spec: Mapping[str, Any], calls: Calls | None
) -> Callable[[RoomEvent, RoomContext, ConversationState], bool]:
    """A rule's scripted predicate: each call answers the next of its
    ``answers``, the last repeating, once recorded under its name."""
    answers = list(spec["answers"])
    recorded = [] if calls is None else calls.setdefault(spec["name"], [])
    asked = 0

    def predicate(event: RoomEvent, context: RoomContext, state: ConversationState) -> bool:
        nonlocal asked
        recorded.append(
            {
                "event_id": event.id,
                "room_id": context.room.id,
                "phase": getattr(state.phase, "value", state.phase),
                "active_agent_id": state.active_agent_id,
            }
        )
        answer = answers[min(asked, len(answers) - 1)]
        asked += 1
        return answer

    return predicate


async def _save_conversation_state(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    room = await kit.store.get_room(spec["room_id"])
    state = ConversationState() if room is None else get_conversation_state(room)
    for transition in spec["transitions"]:
        state = state.transition(
            transition["to_phase"],
            to_agent=transition.get("to_agent"),
            reason=transition.get("reason", ""),
            metadata=transition.get("metadata"),
        )
    await save_conversation_state(kit.store, spec["room_id"], state)


async def _default_route(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> str | None:
    identity_id = spec.get("identity_id")
    return await DefaultInboundRoomRouter(kit.store).route(
        spec["channel_id"],
        ChannelType(spec["channel_type"]),
        participant_id=spec.get("participant_id"),
        organization_id=spec.get("organization_id"),
        identity=None if identity_id is None else Identity(id=identity_id),
    )


ROUTING_CALLS: dict[str, Call] = {
    "save_conversation_state": _save_conversation_state,
    "default_router.route": _default_route,
}

ROUTING_ARGUMENTS: dict[str, set[str]] = {
    "save_conversation_state": {"room_id", "transitions"},
    "default_router.route": {
        "channel_id",
        "channel_type",
        "participant_id",
        "identity_id",
        "organization_id",
    },
}
