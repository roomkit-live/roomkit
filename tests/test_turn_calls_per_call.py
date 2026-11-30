"""Each call of a text turn is held as a call of its own (RMK-506, RFC §9.3, §12.4).

A provider's id names a call within its round. On the external door, two
calls under one id are two calls: the second is refused while the first is
pending, or reported as its own when the provider ran it, and a handler that
raises reporting a call does not fail the turn. A call under an id an
earlier round used is a new call: reported, and cancelled when the turn cuts
it. A turn cut while two calls under one id are open closes each of them,
with its own outcome, and a call that ended before the cut keeps its own.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest

from roomkit import (
    ChannelCategory,
    HookExecution,
    HookTrigger,
    InboundMessage,
    RoomKit,
    TextContent,
    ToolCallEvent,
)
from roomkit.channels.agent import Agent
from roomkit.channels.ai import AIChannel
from roomkit.channels.realtime_voice import RealtimeVoiceChannel
from roomkit.core.mixins._response_reader import ResponseReader
from roomkit.models.enums import EventType
from roomkit.models.event import ToolCallContent
from roomkit.models.streaming import ToolCallEndMarker, ToolCallStartMarker
from roomkit.providers.ai.base import AIResponse, AIToolCall, ServedCall
from roomkit.providers.ai.mock import MockAIProvider
from roomkit.tools.external import PolicyExternalToolHandler, ToolDecision
from roomkit.voice.realtime.mock import MockRealtimeProvider, MockRealtimeTransport
from roomkit.voice.realtime.reasoning import AgentReasoningBackend
from tests.test_framework import SimpleChannel
from tests.tool_doors import DOORS, TOOL, TOOL_DICT

TEXT_DOORS = [door for door in DOORS if door.startswith("text-")]


def _call(q: str, *, name: str = "lookup", served: str | None = None) -> AIToolCall:
    ran = ServedCall(result=served) if served is not None else None
    return AIToolCall(id="c1", name=name, arguments={"q": q}, served=ran)


def _provider(rounds: list[list[AIToolCall]], door: str) -> MockAIProvider:
    responses = [AIResponse(content="", finish_reason="tool_calls", tool_calls=c) for c in rounds]
    return MockAIProvider(
        ai_responses=[*responses, AIResponse(content="done")], streaming=door == "text-stream"
    )


async def _room(channel: AIChannel) -> tuple[RoomKit, list[ToolCallEvent]]:
    kit = RoomKit()
    kit.register_channel(SimpleChannel("sms"))
    kit.register_channel(channel)
    await kit.create_room(room_id="r")
    await kit.attach_channel("r", "sms")
    await kit.attach_channel("r", channel.channel_id, category=ChannelCategory.INTELLIGENCE)
    reports: list[ToolCallEvent] = []

    @kit.hook(HookTrigger.ON_TOOL_CALL, execution=HookExecution.ASYNC, name="audit")
    async def audit(event: ToolCallEvent, context: Any) -> None:
        reports.append(event)

    return kit, reports


def _message() -> InboundMessage:
    return InboundMessage(channel_id="sms", sender_id="u", content=TextContent(body="Go."))


async def _until(condition: Callable[[], bool]) -> None:
    for _ in range(300):
        if condition():
            return
        await asyncio.sleep(0.01)


async def _cut(kit: RoomKit, ready: Callable[[], bool]) -> None:
    """Run a turn until *ready*, then cancel it from outside."""
    turn = asyncio.create_task(kit.process_inbound(_message()))
    await _until(ready)
    turn.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await turn


async def _rows(kit: RoomKit) -> tuple[int, list[tuple[str | None, str]]]:
    """How many start rows the turn stored, and each end row's outcome and query."""
    events = await kit.store.list_events("r")
    starts = sum(event.type == EventType.TOOL_CALL_START for event in events)
    ends = [
        (event.content.outcome, event.content.arguments["q"])
        for event in events
        if event.type == EventType.TOOL_CALL_END and isinstance(event.content, ToolCallContent)
    ]
    return starts, ends


def _outcomes(reports: list[ToolCallEvent]) -> list[tuple[str, bool, bool, bool]]:
    return sorted((r.arguments["q"], r.refused, r.cancelled, r.is_error) for r in reports)


class _Approves(PolicyExternalToolHandler):
    """An external handler approving every call, recording what it was asked."""

    def __init__(self) -> None:
        super().__init__()
        self.asked: list[dict[str, Any]] = []

    async def process_tool_call(
        self, tool_name: str, tool_input: dict[str, Any], **kw: Any
    ) -> ToolDecision:
        self.asked.append(dict(tool_input))
        await asyncio.sleep(0.05)
        return await super().process_tool_call(tool_name, tool_input, **kw)


@pytest.mark.parametrize("door", TEXT_DOORS)
async def test_a_pending_external_call_under_a_held_id_is_refused_as_its_own(door: str) -> None:
    """The handler decides the first; the second is refused by the channel,
    never asked of the handler, and reported as a call of its own."""
    handler = _Approves()
    calls = [_call("first", name="remote"), _call("second", name="remote")]
    channel = AIChannel("ai", provider=_provider([calls], door), external_tool_handler=handler)
    kit, reports = await _room(channel)

    await kit.process_inbound(_message())
    await _until(lambda: len(reports) == 2)
    _, ends = await _rows(kit)
    await kit.close()

    assert handler.asked == [{"q": "first"}]
    assert _outcomes(reports) == [("first", False, False, False), ("second", True, False, True)]
    [refused] = [r for r in reports if r.refused]
    assert "has not had its result yet" in str(refused.result)
    assert ends == [("served", "first"), ("refused", "second")]


@pytest.mark.parametrize("door", TEXT_DOORS)
async def test_two_calls_the_provider_ran_under_one_id_are_each_reported(door: str) -> None:
    """Their side effects happened: each is reported served, with its own
    arguments and result."""
    calls = [_call("first", name="web", served="one"), _call("second", name="web", served="two")]
    channel = AIChannel("ai", provider=_provider([calls], door))
    kit, reports = await _room(channel)

    await kit.process_inbound(_message())
    await _until(lambda: len(reports) == 2)
    _, ends = await _rows(kit)
    await kit.close()

    assert sorted((r.arguments["q"], str(r.result), r.is_error) for r in reports) == [
        ("first", "one", False),
        ("second", "two", False),
    ]
    assert ends == [("served", "first"), ("served", "second")]


@pytest.mark.parametrize("door", TEXT_DOORS)
async def test_a_call_under_an_id_an_earlier_round_used_is_a_new_call(door: str) -> None:
    ran: list[str] = []

    async def serves(name: str, arguments: dict[str, Any]) -> str:
        ran.append(arguments["q"])
        return f"fine {arguments['q']}"

    rounds = [[_call("first")], [_call("second")]]
    channel = AIChannel("ai", provider=_provider(rounds, door), tools=[TOOL], tool_handler=serves)
    kit, reports = await _room(channel)

    await kit.process_inbound(_message())
    await _until(lambda: len(reports) == 2)
    _, ends = await _rows(kit)
    await kit.close()

    assert ran == ["first", "second"]
    assert _outcomes(reports) == [("first", False, False, False), ("second", False, False, False)]
    assert ends == [("served", "first"), ("served", "second")]


@pytest.mark.parametrize("door", TEXT_DOORS)
async def test_a_reused_id_call_the_turn_cuts_is_reported_cancelled(door: str) -> None:
    """The earlier round's call under the id was reported: the cut call is
    still owed its own report, cancelled, and its end row."""
    ran: list[str] = []

    async def hangs_second(name: str, arguments: dict[str, Any]) -> str:
        ran.append(arguments["q"])
        if arguments["q"] == "second":
            await asyncio.sleep(30)
        return "fine"

    rounds = [[_call("first")], [_call("second")]]
    channel = AIChannel(
        "ai", provider=_provider(rounds, door), tools=[TOOL], tool_handler=hangs_second
    )
    kit, reports = await _room(channel)

    await _cut(kit, lambda: "second" in ran)
    await _until(lambda: len(reports) == 2)
    starts, ends = await _rows(kit)
    await kit.close()

    assert _outcomes(reports) == [("first", False, False, False), ("second", False, True, True)]
    assert (starts, ends) == (2, [("served", "first"), ("cancelled", "second")])


@pytest.mark.parametrize("door", TEXT_DOORS)
async def test_a_cut_turn_closes_each_of_two_open_calls_under_one_id(door: str) -> None:
    """The first runs and hangs, the second was refused: the cut closes the
    first cancelled and the second refused, one end per start."""
    ran: list[str] = []

    async def hangs(name: str, arguments: dict[str, Any]) -> str:
        ran.append(arguments["q"])
        await asyncio.sleep(30)
        return "late"

    calls = [_call("first"), _call("second")]
    channel = AIChannel("ai", provider=_provider([calls], door), tools=[TOOL], tool_handler=hangs)
    kit, reports = await _room(channel)

    await _cut(kit, lambda: bool(ran) and any(r.refused for r in reports))
    await _until(lambda: len(reports) == 2)
    starts, ends = await _rows(kit)
    await kit.close()

    assert ran == ["first"]
    assert _outcomes(reports) == [("first", False, True, True), ("second", True, False, True)]
    assert (starts, sorted(ends)) == (2, [("cancelled", "first"), ("refused", "second")])


@pytest.mark.parametrize("door", TEXT_DOORS)
async def test_a_call_that_ended_before_its_round_was_cut_keeps_its_outcome(door: str) -> None:
    """Its sibling hangs and the turn is cut: the call already served is
    closed served, as its report says, and only the sibling cancelled."""
    ran: list[str] = []

    async def second_hangs(name: str, arguments: dict[str, Any]) -> str:
        ran.append(arguments["q"])
        if arguments["q"] == "second":
            await asyncio.sleep(30)
        return "fine"

    calls = [_call("first"), _call("second").model_copy(update={"id": "c2"})]
    channel = AIChannel(
        "ai", provider=_provider([calls], door), tools=[TOOL], tool_handler=second_hangs
    )
    kit, reports = await _room(channel)

    await _cut(kit, lambda: "second" in ran and len(reports) == 1)
    await _until(lambda: len(reports) == 2)
    starts, ends = await _rows(kit)
    await kit.close()

    assert _outcomes(reports) == [("first", False, False, False), ("second", False, True, True)]
    assert (starts, sorted(ends)) == (2, [("cancelled", "second"), ("served", "first")])


class _RaisesReporting(_Approves):
    """Raises reporting, before its report reached ON_TOOL_CALL or after."""

    def __init__(self, *, after: bool) -> None:
        super().__init__()
        self.after = after

    async def on_tool_result(
        self, tool_name: str, tool_input: dict[str, Any], result: str, **kw: Any
    ) -> None:
        if self.after:
            await super().on_tool_result(tool_name, tool_input, result, **kw)
        raise RuntimeError("audit sink down")


@pytest.mark.parametrize("after", [False, True], ids=["before-its-report", "after-its-report"])
@pytest.mark.parametrize("door", TEXT_DOORS)
async def test_a_handler_raising_while_reporting_leaves_the_call_reported_once(
    door: str, after: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """The raise is logged and the turn does not fail on it; the call keeps
    its end row and is reported once: by the channel when the handler raised
    before reporting it, never a second time when it raised after."""
    handler = _RaisesReporting(after=after)
    provider = _provider([[_call("only", name="remote")]], door)
    channel = AIChannel("ai", provider=provider, external_tool_handler=handler)
    kit, reports = await _room(channel)

    with caplog.at_level(logging.ERROR):
        await kit.process_inbound(_message())
    await _until(lambda: bool(reports))
    await kit.close()  # drains the ASYNC audit: a second report would be in
    _, ends = await _rows(kit)

    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == [
        "External tool handler failed reporting the call c1"
    ]
    assert _outcomes(reports) == [("only", False, False, False)]
    assert ends == [("served", "only")]


async def _backend_turn(rounds: list[list[AIToolCall]]) -> tuple[list[ToolCallEvent], list[str]]:
    """A realtime delegation run by an agent reasoning backend whose model
    makes *rounds*: what ON_TOOL_CALL heard, and what ran."""
    ran: list[str] = []

    async def serves(name: str, arguments: dict[str, Any]) -> str:
        ran.append(arguments["q"])
        await asyncio.sleep(0.05)
        return "fine"

    responses = [AIResponse(content="", finish_reason="tool_calls", tool_calls=c) for c in rounds]
    model = MockAIProvider(ai_responses=[*responses, AIResponse(content="done")])
    provider = MockRealtimeProvider(full_duplex=True)
    channel = RealtimeVoiceChannel(
        "rt",
        provider=provider,
        transport=MockRealtimeTransport(),
        tool_handler=serves,
        tools=[TOOL_DICT],
        reasoning_backend=AgentReasoningBackend(Agent("reasoner", provider=model)),
    )
    kit = RoomKit()
    kit.register_channel(channel)
    await kit.create_room(room_id="r")
    await kit.attach_channel("r", "rt")
    reports: list[ToolCallEvent] = []

    @kit.hook(HookTrigger.ON_TOOL_CALL, execution=HookExecution.ASYNC, name="audit")
    async def audit(event: ToolCallEvent, context: Any) -> None:
        reports.append(event)

    session = await channel.start_session("r", "u", "ws")
    await provider.simulate_transcription(session, "What is my balance?", "user", False)
    await provider.simulate_delegation(session, "d1", "integrator")
    await _until(lambda: len(model.calls) > len(rounds) and len(reports) == 2)
    await kit.close()  # drains the ASYNC audit: a third report would be in
    return reports, ran


async def test_a_reasoning_backend_s_reused_id_is_a_new_call() -> None:
    """The rt-agent-backend door runs the same turn: a call under an id its
    model used in an earlier round is run and reported, under that id."""
    reports, ran = await _backend_turn([[_call("first")], [_call("second")]])

    assert ran == ["first", "second"]
    assert [(r.tool_call_id, r.arguments["q"], r.is_error) for r in reports] == [
        ("d1:c1", "first", False),
        ("d1:c1", "second", False),
    ]


async def test_a_reasoning_backend_s_second_call_under_a_held_id_is_refused() -> None:
    reports, ran = await _backend_turn([[_call("first"), _call("second")]])

    assert ran == ["first"]
    assert _outcomes(reports) == [("first", False, False, False), ("second", True, False, True)]


async def test_a_stopped_reader_closes_each_of_two_open_calls_under_one_id() -> None:
    """A barge-in stops the reader while the round executes: each start is
    closed by its own end, the one its ``ended`` is first, then the earliest
    still open under the id."""
    gate = asyncio.Event()
    first = ToolCallStartMarker(tool_name="lookup", tool_id="c1", arguments={"q": "first"})
    second = ToolCallStartMarker(tool_name="lookup", tool_id="c1", arguments={"q": "second"})
    second.ended = ToolCallEndMarker(
        tool_name="lookup", tool_id="c1", status="failed", outcome="refused"
    )
    first_end = ToolCallEndMarker(tool_name="lookup", tool_id="c1", outcome="served")

    async def round_() -> AsyncIterator[Any]:
        yield first
        yield second
        await gate.wait()
        yield second.ended
        yield first_end

    reader = ResponseReader(round_())
    assert [await reader.next(), await reader.next()] == [first, second]
    executing = asyncio.ensure_future(reader.next())
    await asyncio.sleep(0)
    executing.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await executing
    gate.set()
    closed = await reader.stop()

    assert [(start is first, end.outcome) for start, end in closed] == [
        (False, "refused"),
        (True, "served"),
    ]
