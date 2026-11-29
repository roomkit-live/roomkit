"""What a realtime or a conference tool handler script may do beside its
result (roomkit-specs ``conformance/README.md``, "Scripted realtime
sessions" and "Scripted conference options"): read its call's tool context,
decline the call, or delegate a task from the room of the call.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from roomkit import UnservedToolCallError
from roomkit.tools import current_tool_room, current_tool_room_id
from tests.conformance._tool_context import read_context

if TYPE_CHECKING:
    from roomkit import RoomKit

# The members of a handler script this module reads, and of its ``delegate``.
SCRIPT_MEMBERS = {"returns_context", "declines", "delegate"}
DELEGATE_MEMBERS = {"agent_id", "task", "notify"}


def context_answer() -> dict[str, Any]:
    """The call's tool context, read inside the call as ``tool_context.read``
    reads it, and ``room_metadata``, the metadata of the room
    ``current_tool_room()`` answers (README, ``returns_context``)."""
    room = current_tool_room()
    return read_context() | {"room_metadata": None if room is None else dict(room.metadata)}


async def act(name: str, script: Mapping[str, Any], kit: RoomKit | None) -> None:
    """What the script of tool *name* does past its gate before it answers:
    declines the call with the implementation's unserved signal, or delegates
    its task from the room of the call (RFC §21.4, §23)."""
    if script.get("declines"):
        raise UnservedToolCallError(name)
    if (spec := script.get("delegate")) is None:
        return
    if kit is None:
        raise AssertionError("delegate: no kit")
    room_id = current_tool_room_id()
    if room_id is None:
        raise AssertionError("delegate: the call has no room")
    notify = {"notify": spec["notify"]} if "notify" in spec else {}
    await kit.delegate(room_id, spec["agent_id"], spec["task"], **notify)
