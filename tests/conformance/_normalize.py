"""What a run produced, normalized as the suite compares it.

roomkit-specs ``conformance/README.md`` ("Normalization") defines it: a room
the run created is named ``$r1``, ``$r2``... in the order of its
``room_created``; an index is read without the lifecycle records (§5.1, which
an implementation MAY write) at or below it, an event's ``index`` and a room's
``event_count``, ``latest_index`` and ``delivered_index`` alike; an event of a
timeline is named ``<room>#<index>``, as a value or as an object's key; any
other event id is ``$e1``, ``$e2``... by first appearance; a timestamp is
``@1``, ``@2``... by its order among the run's instants.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from tests.conformance._classifier import ClassifierRecords

_INSTANT = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})$")
_ID_KEYS = frozenset({"id", "event_id", "responds_to", "parent_event_id", "target_event_id"})
# A recording event's ``id`` is the recording's, which its recorder names
# (README, "Scripted conference media"), not an event's: kept as written, in
# the event and in its ``data`` (``expect.media_events``).
_RECORDING_EVENTS = frozenset({"recording_started", "recording_stopped"})
_RECORDING_DATA = "recording event data"


def is_lifecycle_record(event: dict[str, Any]) -> bool:
    """A record the framework writes of a lifecycle change (§5.1): its source
    is the framework's, its visibility ``internal``, its content a system one."""
    source = event.get("source") or {}
    content = event.get("content") or {}
    return (
        source.get("channel_id") == "system"
        and event.get("visibility") == "internal"
        and content.get("type") == "system"
    )


@dataclass
class Observed:
    """What a run produced, in the RFC's serialized form, before normalization."""

    literal_rooms: set[str]
    created_rooms: list[str] = field(default_factory=list)
    timelines: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    rooms: dict[str, Any] = field(default_factory=dict)
    bindings: dict[str, dict[str, Any]] = field(default_factory=dict)
    framework_events: list[dict[str, Any]] = field(default_factory=list)
    ai_events: list[dict[str, Any]] = field(default_factory=list)
    voice_events: list[dict[str, Any]] = field(default_factory=list)
    media_events: list[dict[str, Any]] = field(default_factory=list)
    hooks: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    hook_order: list[str] = field(default_factory=list)
    channel_closes: list[str] = field(default_factory=list)
    sources: dict[str, list[str]] = field(default_factory=dict)
    # Per scripted source attached with a delivery, the outcome each emit answered.
    source_emits: dict[str, list[Any]] = field(default_factory=dict)
    deliveries: dict[str, dict[str, list[Any]]] = field(default_factory=dict)
    # Per room and platform channel, each send its mock provider was handed.
    provider_sends: dict[str, dict[str, list[Any]]] = field(default_factory=dict)
    # Per WebSocket channel and recording name, what its connections' send
    # and stream functions were handed.
    websocket_sends: dict[str, dict[str, list[Any]]] = field(default_factory=dict)
    contexts: dict[str, dict[str, list[Any]]] = field(default_factory=dict)
    streamed: dict[str, dict[str, list[Any]]] = field(default_factory=dict)
    thinking_events: dict[str, list[Any]] = field(default_factory=dict)
    tool_events: dict[str, list[Any]] = field(default_factory=dict)
    custom_events: dict[str, list[Any]] = field(default_factory=dict)
    presence_events: dict[str, list[Any]] = field(default_factory=dict)
    # Per subscriber a `subscribe_room` call named, the events it read.
    subscribers: dict[str, list[Any]] = field(default_factory=dict)
    # Per subscriber a `status.subscribe` call named, the entries it was handed.
    status_subscribers: dict[str, list[Any]] = field(default_factory=dict)
    # Per scripted predicate of a router rule, the calls it was handed.
    custom_conditions: dict[str, list[Any]] = field(default_factory=dict)
    # Per room and scripted agent, what current_turn_footprint() returned at
    # each read of its scripted memory.
    footprints: dict[str, dict[str, list[Any]]] = field(default_factory=dict)
    text_events: dict[str, list[Any]] = field(default_factory=dict)
    # The id of each realtime session a realtime.start named, to its name.
    realtime_sessions: dict[str, str] = field(default_factory=dict)
    room_callbacks: dict[str, dict[str, list[Any]]] = field(default_factory=dict)
    turns: dict[str, dict[str, list[Any]]] = field(default_factory=dict)
    ingested: dict[str, dict[str, list[Any]]] = field(default_factory=dict)
    compacted: dict[str, dict[str, list[Any]]] = field(default_factory=dict)
    dispatch_turns: dict[str, list[Any]] = field(default_factory=dict)
    observations: dict[str, list[Any]] = field(default_factory=dict)
    tasks: dict[str, list[Any]] = field(default_factory=dict)
    steps: list[Any] = field(default_factory=list)
    actions: dict[str, list[Any]] = field(default_factory=dict)
    models: dict[str, list[Any]] = field(default_factory=dict)
    script_executors: dict[str, Any] = field(default_factory=dict)
    sandbox_executors: dict[str, Any] = field(default_factory=dict)
    continuations: dict[str, list[str]] = field(default_factory=dict)
    speak_turns: dict[str, list[Any]] = field(default_factory=dict)
    thinker_calls: dict[str, list[Any]] = field(default_factory=dict)
    classifiers: ClassifierRecords = field(default_factory=ClassifierRecords)
    ai_routes: dict[str, list[Any]] = field(default_factory=dict)
    acp_wire: dict[str, list[Any]] = field(default_factory=dict)
    processes: dict[str, list[Any]] = field(default_factory=dict)
    mcp_calls: dict[str, list[Any]] = field(default_factory=dict)
    mcp_listings: dict[str, int] = field(default_factory=dict)
    acp_handlers: dict[str, list[Any]] = field(default_factory=dict)
    external_handlers: dict[str, list[Any]] = field(default_factory=dict)
    acp_permissions: dict[str, list[Any]] = field(default_factory=dict)
    acp_prompts: dict[str, list[Any]] = field(default_factory=dict)
    acp_mcp_requests: dict[str, list[Any]] = field(default_factory=dict)
    acp_context_requests: dict[str, list[Any]] = field(default_factory=dict)
    executors: dict[str, list[Any]] = field(default_factory=dict)
    turn_ends: dict[str, list[Any]] = field(default_factory=dict)
    killed_owner_frames: list[str] = field(default_factory=list)
    reserved_turns: dict[str, list[Any]] = field(default_factory=dict)
    participants: dict[str, list[Any]] = field(default_factory=dict)
    resolver: list[dict[str, Any]] = field(default_factory=list)
    router_calls: list[dict[str, Any]] = field(default_factory=list)
    media_resolver: list[dict[str, Any]] = field(default_factory=list)
    requests: list[str] = field(default_factory=list)
    tool_audit: list[Any] = field(default_factory=list)
    session_audit: list[Any] = field(default_factory=list)
    own_audit: list[Any] = field(default_factory=list)
    trace_callbacks: dict[str, list[Any]] = field(default_factory=dict)
    completions: dict[str, list[Any]] = field(default_factory=dict)


class Normalizer:
    """Rewrites the ids, indexes and instants of one run's records."""

    def __init__(self, observed: Observed) -> None:
        self._rooms: dict[str, str] = {room: room for room in observed.literal_rooms}
        for room_id in observed.created_rooms:
            if room_id not in self._rooms:
                self._rooms[room_id] = (
                    f"$r{sum(a.startswith('$r') for a in self._rooms.values()) + 1}"
                )
        self._events: dict[str, str] = {}
        self._lifecycle: dict[str, list[int]] = {}
        for room_id, events in observed.timelines.items():
            self._lifecycle[room_id] = [e["index"] for e in events if is_lifecycle_record(e)]
            for event in events:
                if not is_lifecycle_record(event):
                    index = self.index(room_id, event["index"])
                    self._events[event["id"]] = f"{self.room(room_id)}#{index}"
        self._others: dict[str, str] = {}
        # A realtime session a realtime.start named reads as its name.
        self._sessions = dict(observed.realtime_sessions)
        # Human-input requests are $p1, $p2... in the order the run showed them.
        self._requests = {
            pending_id: f"$p{number}" for number, pending_id in enumerate(observed.requests, 1)
        }
        self._instants = sorted(set(_instants(observed)))
        # The ids of no timeline are named in the order the step outcomes,
        # then the framework events, show them first.
        self.value(observed.steps)
        self.value(observed.framework_events)

    def room(self, room_id: str) -> str:
        """The alias of a room."""
        return self._rooms.get(room_id, room_id)

    def index(self, room_id: str, index: int) -> int:
        """*index* without the room's lifecycle records at or below it."""
        return index - bisect.bisect_right(self._lifecycle.get(room_id, []), index)

    def count(self, room_id: str, count: int) -> int:
        """A count of indexes given out, without the lifecycle records'."""
        return count - bisect.bisect_left(self._lifecycle.get(room_id, []), count)

    def value(self, value: Any, key: str | None = None) -> Any:
        """*value* with its ids, indexes and instants normalized."""
        if isinstance(value, dict):
            return self._object(value, key)
        if isinstance(value, list):
            return [self.value(item, key) for item in value]
        if isinstance(value, str):
            return self._string(value, key)
        return value

    def _object(self, value: dict[str, Any], member: str | None) -> dict[str, Any]:
        indexes = self._indexes_of(value)
        named = value.get("event")
        recording = isinstance(named, str) and named in _RECORDING_EVENTS
        # A participant's or an identity's id is the scenario's own (§5.5,
        # §5.6), as are a voice session's id, an ACP option's id and the id of
        # a voice a TTS catalog lists (§12.2).
        own_id = (
            (member == "session" and "participant_id" in value and "channel_id" in value)
            or (member == "voices" and "gender" in value and "description" in value)
            or "identification" in value
            or "channel_addresses" in value
            or (value.get("type") in ("select", "boolean") and "currentValue" in value)
            or recording
            or member == _RECORDING_DATA
        )
        result: dict[str, Any] = {}
        for key, item in value.items():
            if key in indexes and isinstance(item, int) and not isinstance(item, bool):
                result[self._key(key)] = indexes[key](item)
            elif own_id and key == "id":
                result[key] = item
            elif recording and key == "data" and isinstance(item, dict):
                result[key] = self._object(item, _RECORDING_DATA)
            else:
                result[self._key(key)] = self.value(item, key)
        self._follows_index(value, result)
        return result

    def _follows_index(self, event: dict[str, Any], read: dict[str, Any]) -> None:
        """Reads the row a streamed text names (``metadata.follows_index``, RFC
        §6.4) as an index of its room, in *read*, *event* once normalized."""
        room_id, metadata = event.get("room_id"), read.get("metadata")
        if not (isinstance(room_id, str) and "source" in event and isinstance(metadata, dict)):
            return
        raw = metadata.get("follows_index")
        if isinstance(raw, int) and not isinstance(raw, bool):
            metadata["follows_index"] = self.index(room_id, raw)

    def _key(self, key: str) -> str:
        """An object's key, an event of a timeline's id named as its event, a
        named realtime session's id as its name."""
        return self._events.get(key, self._sessions.get(key, key))

    def _indexes_of(self, value: dict[str, Any]) -> dict[str, Any]:
        """How the members of *value* that hold an index of its room are read."""
        room_id = value.get("room_id")
        context_room = value.get("room")
        if isinstance(context_room, dict) and "history_start_index" in value:
            context_id = context_room.get("id")
            if isinstance(context_id, str):
                return {
                    "history_start_index": lambda raw: (
                        0 if raw == 0 else self.index(context_id, raw)
                    )
                }
        if isinstance(room_id, str) and "source" in value and "index" in value:
            return {"index": lambda raw: self.index(room_id, raw)}
        room = value.get("id")
        if isinstance(room, str) and "event_count" in value and "status" in value:

            def latest(raw: int) -> int | None:
                index = self.index(room, raw)
                return index if index >= 0 else None

            return {
                "event_count": lambda raw: self.count(room, raw),
                "latest_index": latest,
                "delivered_index": lambda raw: max(self.index(room, raw), -1),
            }
        if isinstance(room_id, str) and value.get("event") == "delivery_skipped":
            # The indexes a delivery lane skipped (§8.2), read as an event's.
            return {
                "from_index": lambda raw: self.index(room_id, raw),
                "to_index": lambda raw: self.index(room_id, raw),
            }
        return {}

    def _string(self, value: str, key: str | None) -> str:
        if value in self._rooms:
            return self._rooms[value]
        if value in self._events:
            return self._events[value]
        if value in self._sessions:
            return self._sessions[value]
        if value in self._others:
            return self._others[value]
        if value in self._requests:
            return self._requests[value]
        if key in _ID_KEYS:
            if value not in self._others:
                self._others[value] = f"$e{len(self._others) + 1}"
            return self._others[value]
        if _INSTANT.match(value):
            return f"@{bisect.bisect_left(self._instants, _parse(value)) + 1}"
        return value


def _parse(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _instants(observed: Observed) -> list[datetime]:
    found: list[datetime] = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, str) and _INSTANT.match(value):
            found.append(_parse(value))

    walk(
        [
            observed.steps,
            observed.actions,
            observed.framework_events,
            observed.hooks,
            observed.turns,
            observed.ingested,
            observed.dispatch_turns,
            observed.deliveries,
            observed.provider_sends,
            observed.websocket_sends,
            observed.streamed,
            observed.room_callbacks,
            observed.timelines,
            observed.rooms,
            observed.bindings,
            observed.observations,
            observed.tasks,
            observed.participants,
            observed.status_subscribers,
        ]
    )
    return found
