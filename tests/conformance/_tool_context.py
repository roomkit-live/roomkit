"""The per-call tool context, read by a host outside every turn and tool call
(RFC §21.4).

roomkit-specs ``conformance/README.md`` ("Calls", ``tool_context.read``):
each accessor read where the runner runs the call, null where it answers its
empty value, ``chain_depth`` 0.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from roomkit import RoomKit, current_turn_host
from roomkit.tools import (
    current_response_metadata,
    current_tool_actor_id,
    current_tool_allowed_names,
    current_tool_call,
    current_tool_chain_depth,
    current_tool_requester,
    current_tool_room,
    current_tool_room_id,
)

if TYPE_CHECKING:
    from tests.conformance._calls import Call
    from tests.conformance._harness import Harness


def read_context() -> dict[str, Any]:
    """Each accessor's answer where it is read, as ``tool_context.read`` gives it."""
    room = current_tool_room()
    names = current_tool_allowed_names()
    call = current_tool_call()
    record = current_response_metadata()
    return {
        "room_id": current_tool_room_id(),
        "room": None if room is None else room.id,
        "actor_id": current_tool_actor_id(),
        "allowed_names": None if names is None else sorted(names),
        "call": None if call is None else call.tool_call_id,
        "chain_depth": current_tool_chain_depth(),
        "requester": current_tool_requester(),
        "response_metadata": None if record is None else dict(record),
        "turn_host": None if current_turn_host() is None else True,
    }


async def _read(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> dict[str, Any]:
    return read_context()


TOOL_CONTEXT_CALLS: dict[str, Call] = {"tool_context.read": _read}
TOOL_CONTEXT_ARGUMENTS: dict[str, set[str]] = {"tool_context.read": set()}
