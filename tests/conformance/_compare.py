"""How a run's records are compared with a scenario's expectations.

roomkit-specs ``conformance/README.md`` ("Expectations", "Normalization",
"Matching") defines it: each record is normalized, then matched against what
the scenario's ``expect`` names; what it does not name is not compared.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from tests.conformance._match import MISSING, Names, framework_mismatches, mismatches
from tests.conformance._normalize import Normalizer, Observed, is_lifecycle_record

# A call's outcome, checked against what its step or its action expects.
Check = tuple[str, Mapping[str, Any] | None, dict[str, Any]]


def compare(expect: Mapping[str, Any], observed: Observed, checks: list[Check]) -> list[str]:
    """Every mismatch between what the run produced and what it should have."""
    normalizer = Normalizer(observed)
    # What the ``$as`` of the steps and of ``expect`` named (README, "Matching").
    names = Names()
    found: list[str] = []
    for path, expected, outcome in checks:
        found.extend(outcome_mismatches(expected, outcome, normalizer, path, names))
    found.extend(_lifecycle_never_delivered(observed))
    found.extend(_indexes_increase(observed))
    comparison = _Comparison(normalizer, observed, expect, names)
    comparison.records()
    comparison.hooks()
    comparison.channel_calls()
    comparison.side_effects()
    comparison.models()
    return found + comparison.found


class _Comparison:
    """The comparison of a run's records, the rooms named by their aliases."""

    def __init__(
        self,
        normalizer: Normalizer,
        observed: Observed,
        expect: Mapping[str, Any],
        names: Names,
    ):
        self.normalizer = normalizer
        self.names = names
        self.observed = observed
        self.expect = expect
        self.rooms = {normalizer.room(room_id): room_id for room_id in observed.timelines}
        self.found: list[str] = []

    def _room(self, alias: str) -> str:
        return self.rooms.get(alias, alias)

    def _created(self) -> list[Any]:
        """The records of the rooms the run created and the scenario does not
        name, in the order of their ``room_created``: ``$created`` in
        ``rooms`` (README, "Normalization")."""
        minted = sorted(
            (alias for alias in self.rooms if alias.startswith("$r")),
            key=lambda alias: int(alias[2:]),
        )
        return [self.observed.rooms.get(self.rooms[alias], MISSING) for alias in minted]

    def _check(self, expected: Any, actual: Any, path: str) -> None:
        self.found.extend(mismatches(expected, self.normalizer.value(actual), path, self.names))

    def _footprint(self, room_id: str, footprint: Any) -> Any:
        """A recorded footprint, each piece its history replays at its index
        read without the room's lifecycle records (README, ``footprints``)."""
        if footprint is None:
            return None
        replayed = [
            [self.normalizer.index(room_id, index), turn, tokens]
            for index, turn, tokens in footprint["replayed"]
        ]
        return {**footprint, "replayed": replayed}

    def records(self) -> None:
        for alias, expected in self.expect.get("timeline", {}).items():
            events = self.observed.timelines.get(self._room(alias), [])
            kept = [event for event in events if not is_lifecycle_record(event)]
            self._check(expected, kept, f"timeline.{alias}")
        for alias, expected in self.expect.get("rooms", {}).items():
            actual = (
                self._created()
                if alias == "$created"
                else self.observed.rooms.get(self._room(alias), MISSING)
            )
            self._check(expected, actual, f"rooms.{alias}")
        for alias, channels in self.expect.get("bindings", {}).items():
            held = self.observed.bindings.get(self._room(alias), {})
            for channel_id, expected in channels.items():
                actual = held.get(channel_id, MISSING)
                self._check(expected, actual, f"bindings.{alias}.{channel_id}")
        for alias, expected in self.expect.get("lifecycle", {}).items():
            events = self.observed.timelines.get(self._room(alias), [])
            records = [event for event in events if is_lifecycle_record(event)]
            # An implementation that writes no lifecycle record passes (§5.1).
            if records:
                self._check(expected, records, f"lifecycle.{alias}")
        grouped: dict[str, list[Any]] = {}
        for event in self.normalizer.value(self.observed.framework_events):
            grouped.setdefault(event.get("room_id", "*"), []).append(event)
        for alias, events in self.expect.get("framework_events", {}).items():
            actual = grouped.get(alias, [])
            path = f"framework_events.{alias}"
            self.found.extend(framework_mismatches(events, actual, path, self.names))
        for member in ("ai_events", "voice_events", "media_events"):
            apart: dict[str, list[Any]] = {}
            for event in self.normalizer.value(getattr(self.observed, member)):
                apart.setdefault(event.get("room_id", "*"), []).append(event)
            for alias, events in self.expect.get(member, {}).items():
                actual = apart.get(alias, [])
                path = f"{member}.{alias}"
                self.found.extend(framework_mismatches(events, actual, path, self.names))

    def hooks(self) -> None:
        for name, expected in self.expect.get("hooks", {}).items():
            self._check(expected, self.observed.hooks.get(name, []), f"hooks.{name}")
        if "hook_order" in self.expect:
            named = set(self.expect["hook_order"])
            order = [name for name in self.observed.hook_order if name in named]
            self._check(self.expect["hook_order"], order, "hook_order")
        for channel_id, expected in self.expect.get("sources", {}).items():
            calls = self.observed.sources.get(channel_id, [])
            self._check(expected, calls, f"sources.{channel_id}")
        for channel_id, expected in self.expect.get("source_emits", {}).items():
            outcomes = self.observed.source_emits.get(channel_id, [])
            self._check(expected, outcomes, f"source_emits.{channel_id}")
        if "channel_closes" in self.expect:
            closes = self.observed.channel_closes
            self._check(self.expect["channel_closes"], closes, "channel_closes")

    def channel_calls(self) -> None:
        kinds = (
            "deliveries",
            "provider_sends",
            "contexts",
            "streamed",
            "turns",
            "ingested",
            "compacted",
        )
        for kind in (*kinds, "room_callbacks"):
            recorded = getattr(self.observed, kind)
            for alias, channels in self.expect.get(kind, {}).items():
                per_room = recorded.get(self._room(alias), {})
                for channel_id, expected in channels.items():
                    actual = per_room.get(channel_id, [])
                    self._check(expected, actual, f"{kind}.{alias}.{channel_id}")
        for channel_id, names in self.expect.get("websocket_sends", {}).items():
            per_channel = self.observed.websocket_sends.get(channel_id, {})
            for name, expected in names.items():
                actual = per_channel.get(name, [])
                self._check(expected, actual, f"websocket_sends.{channel_id}.{name}")

    def models(self) -> None:
        if "resolver" in self.expect:
            self._check(self.expect["resolver"], self.observed.resolver, "resolver")
        if "router_calls" in self.expect:
            self._check(self.expect["router_calls"], self.observed.router_calls, "router_calls")
        if "media_resolver" in self.expect:
            expected = self.expect["media_resolver"]
            self._check(expected, self.observed.media_resolver, "media_resolver")
        for strategy_id, expected in self.expect.get("dispatch_turns", {}).items():
            actual = self.observed.dispatch_turns.get(strategy_id, [])
            self._check(expected, actual, f"dispatch_turns.{strategy_id}")
        for channel_id, expected in self.expect.get("models", {}).items():
            actual = self.observed.models.get(channel_id, [])
            self._check(expected, actual, f"models.{channel_id}")
        for channel_id, expected in self.expect.get("ai_routes", {}).items():
            actual = self.observed.ai_routes.get(channel_id, [])
            self._check(expected, actual, f"ai_routes.{channel_id}")
        self.acp()
        self.continuations()
        self.speaking()
        self.external_handlers()
        self.executors()
        for channel_id, expected in self.expect.get("script_executors", {}).items():
            actual = self.observed.script_executors.get(channel_id, MISSING)
            self._check(expected, actual, f"script_executors.{channel_id}")
        self.sandbox_executors()
        for kind in ("tool_audit", "session_audit", "own_audit"):
            if kind in self.expect:
                self._check(self.expect[kind], getattr(self.observed, kind), kind)
        for name, expected in self.expect.get("trace_callbacks", {}).items():
            actual = self.observed.trace_callbacks.get(name, MISSING)
            self._check(expected, actual, f"trace_callbacks.{name}")
        for name, expected in self.expect.get("completions", {}).items():
            actual = self.observed.completions.get(name, [])
            self._check(expected, actual, f"completions.{name}")

    def executors(self) -> None:
        """What the run's executors did, and what its turn backend's fixtures
        recorded of the kit's turns."""
        for kind in ("executors", "turn_ends", "reserved_turns"):
            observed = getattr(self.observed, kind)
            for name, expected in self.expect.get(kind, {}).items():
                self._check(expected, observed.get(name, []), f"{kind}.{name}")
        if "killed_owner_frames" in self.expect:
            self._check(
                self.expect["killed_owner_frames"],
                self.observed.killed_owner_frames,
                "killed_owner_frames",
            )

    def external_handlers(self) -> None:
        for channel_id, expected in self.expect.get("external_handlers", {}).items():
            actual = self.observed.external_handlers.get(channel_id, MISSING)
            self._check(expected, actual, f"external_handlers.{channel_id}")

    def sandbox_executors(self) -> None:
        for channel_id, expected in self.expect.get("sandbox_executors", {}).items():
            actual = self.observed.sandbox_executors.get(channel_id, MISSING)
            self._check(expected, actual, f"sandbox_executors.{channel_id}")

    def continuations(self) -> None:
        for channel_id, expected in self.expect.get("continuations", {}).items():
            actual = self.observed.continuations.get(channel_id, MISSING)
            self._check(expected, actual, f"continuations.{channel_id}")

    def speaking(self) -> None:
        for kind in ("speak_turns", "thinker_calls"):
            for channel_id, expected in self.expect.get(kind, {}).items():
                actual = getattr(self.observed, kind).get(channel_id, MISSING)
                self._check(expected, actual, f"{kind}.{channel_id}")
        for owner, expected in self.expect.get("classifier_calls", {}).items():
            actual = self.observed.classifiers.calls.get(owner, MISSING)
            self._check(expected, actual, f"classifier_calls.{owner}")

    def acp(self) -> None:
        for kind in (
            "acp_wire",
            "processes",
            "mcp_calls",
            "acp_prompts",
            "acp_mcp_requests",
            "acp_context_requests",
            "acp_permissions",
            "acp_handlers",
        ):
            recorded = getattr(self.observed, kind)
            for channel_id, expected in self.expect.get(kind, {}).items():
                self._check(expected, recorded.get(channel_id, []), f"{kind}.{channel_id}")
        for label, expected in self.expect.get("mcp_listings", {}).items():
            actual = self.observed.mcp_listings.get(label, MISSING)
            self._check(expected, actual, f"mcp_listings.{label}")

    def side_effects(self) -> None:
        for kind in (
            "observations",
            "tasks",
            "participants",
            "thinking_events",
            "text_events",
            "tool_events",
            "custom_events",
            "presence_events",
        ):
            recorded = getattr(self.observed, kind)
            for alias, expected in self.expect.get(kind, {}).items():
                self._check(expected, recorded.get(self._room(alias), []), f"{kind}.{alias}")
        for name, expected in self.expect.get("subscribers", {}).items():
            read = self.observed.subscribers.get(name, [])
            self._check(expected, read, f"subscribers.{name}")
        for kind in ("status_subscribers", "custom_conditions"):
            recorded = getattr(self.observed, kind)
            for name, expected in self.expect.get(kind, {}).items():
                self._check(expected, recorded.get(name, []), f"{kind}.{name}")
        for alias, by_agent in self.expect.get("footprints", {}).items():
            room = self._room(alias)
            read = self.observed.footprints.get(room, {})
            for agent, expected in by_agent.items():
                actual = [self._footprint(room, item) for item in read.get(agent, [])]
                self._check(expected, actual, f"footprints.{alias}.{agent}")
        for label, expected in self.expect.get("actions", {}).items():
            outcomes = self.observed.actions.get(label, [])
            path = f"actions.{label}"
            self.found.extend(_outcomes_of(expected, outcomes, self.normalizer, path, self.names))


def outcome_mismatches(
    expected: Mapping[str, Any] | None,
    outcome: dict[str, Any],
    normalizer: Normalizer,
    path: str,
    names: Names | None = None,
) -> list[str]:
    """How a call's outcome differs from what is expected of it."""
    names = names if names is not None else Names()
    error = outcome["error"]
    expected = expected or {}
    if "error" in expected:
        want = expected["error"]
        want = want if isinstance(want, dict) else {"name": want}
        if error is None:
            return [f"{path}: expected the error {want}, the call returned {outcome['result']!r}"]
        return mismatches(want, error, f"{path}.error", names)
    if error is not None:
        return [f"{path}: unexpected error {error}"]
    if "result" in expected:
        return mismatches(
            expected["result"], normalizer.value(outcome["result"]), f"{path}.result", names
        )
    return []


def _outcomes_of(
    expected: Any,
    outcomes: list[dict[str, Any]],
    normalizer: Normalizer,
    path: str,
    names: Names,
) -> list[str]:
    """A label's outcomes, in order, or in any order under ``$unordered``."""
    unordered = isinstance(expected, dict)
    wanted = expected["$unordered"] if unordered else expected
    if len(outcomes) != len(wanted):
        return [f"{path}: expected {len(wanted)} runs, got {len(outcomes)}"]
    if not unordered:
        found: list[str] = []
        for position, (want, got) in enumerate(zip(wanted, outcomes, strict=True)):
            found.extend(outcome_mismatches(want, got, normalizer, f"{path}[{position}]", names))
        return found
    remaining = list(outcomes)
    for want in wanted:
        match = None
        for got in remaining:
            trial = names.copy()
            if not outcome_mismatches(want, got, normalizer, path, trial):
                match = got
                names.take(trial)
                break
        if match is None:
            return [f"{path}: no outcome matches {want!r}"]
        remaining.remove(match)
    return []


def _indexes_increase(observed: Observed) -> list[str]:
    """A room's indexes are given out once each (§8.1)."""
    found: list[str] = []
    for room_id, events in observed.timelines.items():
        indexes = [event["index"] for event in events]
        if any(later <= earlier for earlier, later in zip(indexes, indexes[1:], strict=False)):
            found.append(f"timeline.{room_id}: an index is held twice: {indexes}")
    return found


def _lifecycle_never_delivered(observed: Observed) -> list[str]:
    """A lifecycle record (§5.1) is never delivered, nor handed to a turn."""
    records = {
        event["id"]
        for events in observed.timelines.values()
        for event in events
        if is_lifecycle_record(event)
    }
    found: list[str] = []
    for kind in ("deliveries", "turns"):
        for room_id, channels in getattr(observed, kind).items():
            for channel_id, events in channels.items():
                if any(event.get("id") in records for event in events):
                    found.append(f"{kind}.{room_id}.{channel_id}: lifecycle record delivered")
    # A platform channel's send hands its provider the event it delivers.
    for room_id, channels in observed.provider_sends.items():
        for channel_id, sends in channels.items():
            if any(send["event"].get("id") in records for send in sends):
                found.append(f"provider_sends.{room_id}.{channel_id}: lifecycle record delivered")
    # A WebSocket connection is sent events, and a stream's end carries one.
    for channel_id, names in observed.websocket_sends.items():
        for name, sends in names.items():
            if any(send.get("event", {}).get("id") in records for send in sends):
                found.append(f"websocket_sends.{channel_id}.{name}: lifecycle record delivered")
    return found
