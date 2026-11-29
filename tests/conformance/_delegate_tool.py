"""The ``delegate_task`` tool kit (README, "Calls"; RFC §23.4).

``delegate_handler`` builds the implementation's DelegateHandler under a name the
later calls use; ``setup_delegation`` serves the tool on an agent, whose model
then calls it, and ``setup_realtime_delegation`` on a realtime voice channel;
``delegate.handle`` is the handler's own call; ``task_cache.put`` the host's
write into the cache of a handler made with one.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from roomkit import RoomKit
from roomkit.tasks import (
    CompletedTaskCache,
    DelegateHandler,
    build_delegate_tool,
    setup_delegation,
    setup_realtime_delegation,
)
from tests.conformance._calls import UnreadableError

if TYPE_CHECKING:
    from tests.conformance._calls import Call
    from tests.conformance._harness import Harness


async def _delegate_handler(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> None:
    options = {
        name: spec[name]
        for name in (
            "notify",
            "default_share_channels",
            "serialize_per_room",
            "max_conversation",
            "max_result_chars",
            "wait_in_task_rooms",
        )
        if name in spec
    }
    cache = CompletedTaskCache() if spec.get("cache") else None
    if cache is not None:
        harness.delegate_caches[spec["handler"]] = cache
    harness.delegate_handlers[spec["handler"]] = DelegateHandler(kit, cache=cache, **options)


async def _setup_delegation(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> None:
    targets = spec.get("targets")
    setup_delegation(
        spec["agent_id"],
        harness.delegate_handlers[spec["handler"]],
        tool=None if targets is None else build_delegate_tool([tuple(t) for t in targets]),
    )


async def _setup_realtime_delegation(
    kit: RoomKit, harness: Harness, spec: Mapping[str, Any]
) -> None:
    """The tool on a realtime voice channel, whose sessions declare it
    (README, ``setup_realtime_delegation``; RFC §23.4)."""
    targets = spec.get("targets")
    setup_realtime_delegation(
        harness.realtime_fixture(kit, spec["channel_id"]).channel,
        harness.delegate_handlers[spec["handler"]],
        tool=None if targets is None else build_delegate_tool([tuple(t) for t in targets]),
    )


async def _handle(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    handler = harness.delegate_handlers[spec["handler"]]
    answer = await handler.handle(spec["room_id"], spec["calling_agent_id"], spec["arguments"])
    return answer


async def _cache_put(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> None:
    cache = harness.delegate_caches.get(spec["handler"])
    if cache is None:
        raise UnreadableError(f"handler {spec['handler']!r} was made with no cache")
    cache.put(
        spec["room_id"],
        spec["agent_id"],
        spec["task"],
        dict(spec["result"]),
        context=spec.get("context"),
    )


DELEGATE_TOOL_CALLS: dict[str, Call] = {
    "delegate_handler": _delegate_handler,
    "setup_delegation": _setup_delegation,
    "setup_realtime_delegation": _setup_realtime_delegation,
    "delegate.handle": _handle,
    "task_cache.put": _cache_put,
}

DELEGATE_TOOL_ARGUMENTS: dict[str, set[str]] = {
    "delegate_handler": {
        "handler",
        "notify",
        "default_share_channels",
        "cache",
        "serialize_per_room",
        "max_conversation",
        "max_result_chars",
        "wait_in_task_rooms",
    },
    "setup_delegation": {"agent_id", "handler", "targets"},
    "setup_realtime_delegation": {"channel_id", "handler", "targets"},
    "delegate.handle": {"handler", "room_id", "calling_agent_id", "arguments"},
    "task_cache.put": {"handler", "room_id", "agent_id", "task", "result", "context"},
}
