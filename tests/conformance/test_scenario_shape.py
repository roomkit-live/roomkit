"""A scenario's top-level members: the checker's citations are accepted, not run."""

from __future__ import annotations

import pytest

from tests.conformance import test_conformance as runner
from tests.conformance._shape import unknown_members


def test_a_missing_feature_skips_before_reading_the_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "PROVIDED_FEATURES", {"message_session"})
    scenario = {"requires_features": ["message_session", "voice"], "setup": {"channels": [{}]}}
    marks = runner._marks("media/example", scenario)
    assert len(marks) == 1
    assert marks[0].name == "skip"
    assert marks[0].kwargs["reason"] == "missing scenario features: voice"


@pytest.mark.parametrize(
    ("member", "problems"),
    [("requirements", []), ("requirement", ["$: requirement"])],
)
def test_requirement_citations_pass_and_unknown_members_do_not(
    member: str, problems: list[str]
) -> None:
    scenario = {"id": "x", "rules": ["§10.4"], member: ["RK-10.4-003"]}
    assert unknown_members(scenario) == problems


@pytest.mark.parametrize(
    ("spawn", "problems"),
    [
        ({"gate": "go", "delay_ms": 5, "do": [], "after_do_gate": "done"}, []),
        ({"fail": "boom"}, ["setup.hooks[0].reactions[0].spawn: fail"]),
        (
            {"do": [{"call": "send_event", "room_id": "$room", "typo": 1}]},
            ["setup.hooks[0].reactions[0].spawn.do[0]: typo"],
        ),
    ],
    ids=["its-members", "a-reaction-s-failure", "an-action-s-typo"],
)
def test_a_spawned_task_takes_a_gate_a_delay_actions_and_an_after_gate(
    spawn: dict[str, object], problems: list[str]
) -> None:
    hook = {"name": "h", "trigger": "before_broadcast", "reactions": [{"spawn": spawn}]}
    assert unknown_members({"setup": {"hooks": [hook]}}) == problems


@pytest.mark.parametrize(
    ("call", "problems"),
    [
        ("register_hook", []),
        ("add_room_hook", []),
        ("hook_engine.add_room_hook", []),
        ("kit_executor.add_owner_room_hook", []),
        ("kit_executor.hook", ["steps[0].hook: as"]),
    ],
)
def test_a_hook_left_unnamed_is_labelled_where_it_is_registered_for_the_kit_or_a_room(
    call: str, problems: list[str]
) -> None:
    step = {"call": call, "hook": {"as": "first", "trigger": "after_broadcast"}}
    if call != "register_hook" and not call.startswith("kit_executor.hook"):
        step["room_id"] = "room-1"
    assert unknown_members({"steps": [step]}) == problems


@pytest.mark.parametrize("member", ["hooks", "room_hooks"])
def test_an_executor_defines_its_hooks_by_name(member: str) -> None:
    hook = {"as": "audit", "trigger": "on_tool_call"}
    scenario = {"setup": {"executors": [{"id": "w1", member: [hook]}]}}
    assert unknown_members(scenario) == [f"setup.executors[0].{member}[0]: as"]


@pytest.mark.parametrize(
    ("finish_reason", "problems"),
    [
        ("length", []),
        (None, []),
        (
            "max_tokens",
            ["setup.channels[0].model.rounds[0].finish_reason: 'max_tokens' is not a stop reason"],
        ),
    ],
)
def test_a_round_ends_on_a_stop_reason_of_the_contract(
    finish_reason: str | None, problems: list[str]
) -> None:
    round_ = {"text": "Half an ans", "finish_reason": finish_reason}
    scenario = {"setup": {"channels": [{"id": "ai", "type": "ai", "model": {"rounds": [round_]}}]}}
    assert unknown_members(scenario) == problems


_MODEL = {"rounds": []}


_MISTYPED = {"channel_data": {"thread_id": 5}}


@pytest.mark.parametrize(
    ("door", "record", "problems"),
    [
        ("parse", "event", []),
        ("on_event", "respond", []),
        ("deliver", "respond", []),
        ("parse", "respond", ["setup.channels[0].parse[0].unchecked.respond"]),
        ("deliver", "event", ["setup.channels[0].deliver[0].unchecked.event"]),
        ("close", "event", ["setup.channels[0].close[0].unchecked.event"]),
    ],
)
def test_a_channel_s_unchecked_names_a_record_its_door_builds(
    door: str, record: str, problems: list[str]
) -> None:
    """A parse's ``unchecked`` names its event, an answer's its responses
    (README, Reactions): any other name is refused when the scenario is
    read, never met as a KeyError mid-run nor ignored; roomkit-rs's
    shape::tests reads the same cases."""
    reaction = {"unchecked": {record: _MISTYPED}}
    channel = {"id": "c", "type": "websocket", door: [reaction]}
    found = unknown_members({"setup": {"channels": [channel]}})
    assert [problem.split(":")[0] for problem in found] == problems


@pytest.mark.parametrize(
    ("channel", "valid"),
    [
        ({"streams": True, "default_deliver_stream": True}, True),
        ({"default_deliver_stream": True}, False),
        ({"streams": True, "default_deliver_stream": False}, False),
        ({"streams": True, "default_deliver_stream": True, "reads_usage": True}, False),
        ({"streams": True, "default_deliver_stream": True, "deliver_stream": []}, False),
        ({"streams": True, "deliver_cut": []}, True),
        ({"steers_room_turns": True, "serializes_room_turns": False}, True),
        ({"steers_room_turns": True}, False),
        ({"model": _MODEL, "steers_room_turns": True, "serializes_room_turns": True}, False),
        ({"model": _MODEL, "tool_call_intents_only": ["a"]}, True),
        ({"model": _MODEL, "tool_call_intents_only": "a"}, False),
        ({"tool_call_intents_required": True}, False),
        ({"model": _MODEL, "serving": "neither"}, True),
        ({"model": _MODEL, "serving": "both"}, False),
        ({"model": _MODEL, "serving": None}, False),
        ({"model": {"stream_text_only": True, "rounds": [{"deltas": ["a"]}]}}, True),
        ({"model": {"stream_text_only": True, "streaming": True, "rounds": []}}, False),
        ({"model": {"stream_text_only": True, "rounds": [{"done": False}]}}, False),
        ({"model": {"refuses_images": "yes", "rounds": []}}, False),
    ],
)
def test_a_channel_s_declarations_are_read_whole(channel: dict, valid: bool) -> None:
    """A channel's default reader and cut reactions, its room-turn
    declarations, an agent's intents lists and serving, a model that streams
    text alone (README, Setup and Scripted agents); roomkit-rs's
    channel_declarations::tests reads the same cases."""
    scenario = {"setup": {"channels": [{"id": "c", "type": "ai", **channel}]}}
    assert (unknown_members(scenario) == []) is valid


@pytest.mark.parametrize(
    ("channel", "problems"),
    [
        ({"id": "sms", "type": "sms", "platform": {"from_number": "+15550000001"}}, []),
        ({"id": "cli", "type": "cli", "platform": {}}, []),
        (
            {"id": "sms", "type": "sms", "platform": {"from_number": 3}},
            ["setup.channels[0].platform.from_number: expected a string"],
        ),
        ({"id": "rcs", "type": "rcs", "platform": {"fallback": False}}, []),
        (
            {"id": "rcs", "type": "rcs", "platform": {"fallback": "no"}},
            ["setup.channels[0].platform.fallback: expected a boolean"],
        ),
        (
            {"id": "sms", "type": "sms", "platform": {"from_address": "a@example.com"}},
            ["setup.channels[0].platform: from_address"],
        ),
        (
            {"id": "sms", "type": "sms", "platform": {}, "capabilities": {}},
            ["setup.channels[0]: capabilities"],
        ),
        (
            {"id": "ws", "type": "websocket", "platform": {}},
            ["setup.channels[0].type: no platform type 'websocket'"],
        ),
    ],
    ids=[
        "an-option",
        "no-option",
        "an-option-s-type",
        "a-flag",
        "a-flag-s-type",
        "another-type-s-option",
        "a-member",
        "a-type",
    ],
)
def test_a_platform_channel_takes_its_type_s_factory_options_alone(
    channel: dict[str, object], problems: list[str]
) -> None:
    assert unknown_members({"setup": {"channels": [channel]}}) == problems


_WS = {"id": "ws", "type": "websocket", "websocket": {}}
_REGISTER = {
    "call": "websocket.register_connection",
    "channel_id": "ws",
    "connection_id": "c1",
    "room_id": "r1",
}


@pytest.mark.parametrize(
    ("scenario", "problems"),
    [
        ({"setup": {"channels": [_WS]}}, []),
        (
            {"setup": {"channels": [{**_WS, "websocket": {"send_timeout_ms": 5}}]}},
            ["setup.channels[0].websocket: expected {}"],
        ),
        (
            {"setup": {"channels": [{**_WS, "type": "sms"}]}},
            ["setup.channels[0].type: a websocket channel is of type 'websocket'"],
        ),
        (
            {"setup": {"channels": [{**_WS, "streams": True}]}},
            ["setup.channels[0]: streams"],
        ),
        ({"steps": [{**_REGISTER, "send_fn": [{"gate": "g", "fail": "gone"}]}]}, []),
        (
            {"steps": [{**_REGISTER, "send_fn": [{"gate": "g", "do": []}]}]},
            ["steps[0].send_fn[0]: do"],
        ),
        (
            {"steps": [{**_REGISTER, "stream_send_fn": [{"when": {"type": "stream_chunk"}}]}]},
            ["steps[0].stream_send_fn[0].when: type"],
        ),
    ],
    ids=["the-channel", "an-option", "a-type", "a-member", "reactions", "an-action", "a-when"],
)
def test_a_websocket_channel_and_its_registrations_take_their_members_alone(
    scenario: dict[str, object], problems: list[str]
) -> None:
    assert unknown_members(scenario) == problems
