"""What a tool answers, and the outcomes the channel decides (RFC §9.3, §21.4; RMK-278).

A handler's return value outside the contract (a mapping, a list of values, a
number, ``None``) reaches the model as JSON, on both tool loops and in realtime,
without failing the turn; so does a hook's replacement. A value with no JSON
form reads as its own text, its class's ``__str__`` or ``__repr__``; one with
none (a plain object, a function, a method, a class, a module) fails its call,
never the turn (RMK-2192, RMK-2296), and so does a handler's slip, such as a
coroutine it forgot to await, whose printing often names an address or a path
(RMK-2299).
An unknown, unavailable or repeated call is a refusal carrying the failure
marker; a declared tool no handler serves goes to ON_TOOL_CALL's hooks with no
result, and fails once if none serves it.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
import re
import threading
import weakref
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import PurePosixPath
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import pytest
from pydantic import BaseModel

from roomkit import HookExecution, HookResult, HookTrigger, RoomContext, RoomKit, ToolCallEvent
from roomkit.channels.ai import AIChannel
from roomkit.channels.realtime_voice import RealtimeVoiceChannel
from roomkit.models.channel import ChannelBinding
from roomkit.models.enums import ChannelType
from roomkit.providers.ai.base import (
    AIImagePart,
    AIResponse,
    AITextPart,
    AITool,
    AIToolCall,
    AIToolResultPart,
)
from roomkit.providers.ai.mock import MockAIProvider
from roomkit.tools.compose import extract_tools
from roomkit.tools.human_input import HumanInputToolHandler
from roomkit.tools.result import as_tool_result, is_unknown_tool_answer
from roomkit.video.vision.mock import MockVisionProvider
from roomkit.video.vision.screen_tool import DescribeScreenTool
from roomkit.video.vision.webcam_tool import ListWebcamsTool
from roomkit.voice.realtime.mock import MockRealtimeProvider, MockRealtimeTransport
from tests.conftest import make_event
from tests.tool_loop_modes import respond

SCHEMA = {"type": "object", "properties": {}}


class _Point(BaseModel):
    x: int
    y: int


@dataclass
class _Pair:
    a: int
    b: str


class _Plain:
    """No JSON form, and no text of its own: Python would print it."""


class _Money:
    """No JSON form, but a text of its own: the ``__str__`` its class writes."""

    def __str__(self) -> str:
        return "12.50 CAD"


class _Tag:
    """No JSON form, but a text of its own: the ``__repr__`` its class writes."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return f"Tag({self.name!r})"


class _Row(SimpleNamespace):
    """A text of its own its class inherits: ``SimpleNamespace``'s ``__repr__``."""


async def _fetch() -> dict[str, int]:
    return {"id": 1}


async def _rows() -> AsyncIterator[int]:
    yield 1


_KEPT = _Plain()  # what a weak proxy refers to, alive for the test


def _refused(type_name: str, hint: str = "") -> str:
    """The ``error_detail`` of a call whose answer has no text of its own."""
    return f"TypeError: Object of type {type_name} is not JSON serializable{hint}"


FORGOT_AWAIT = ": did the handler forget an await?"


async def _settle(value: Any) -> None:
    """Free what a handler's slip made: a coroutine closed, a task run out."""
    if inspect.iscoroutine(value):
        value.close()
    elif isinstance(value, asyncio.Task):
        await value


T = AITool(name="t", description="a tool", parameters=SCHEMA)
VALUES = [["a", "b"], [{"id": 1}], {"ok": True, "n": None}, None, 3]
TYPE_FAILURE = json.dumps({"error": "Tool 't' failed (TypeError)"})


class _Round:
    """One tool round on an AIChannel attached to a kit, with its observers."""

    def __init__(self, *calls: AIToolCall, streaming: bool, vision: bool = False) -> None:
        self.provider = MockAIProvider(
            vision=vision,
            streaming=streaming,
            ai_responses=[
                AIResponse(content="", finish_reason="tool_calls", tool_calls=list(calls)),
                AIResponse(content="done"),
            ],
        )
        self.kit = RoomKit()
        self.observed: list[ToolCallEvent] = []
        self.hook_saw: list[Any] = []

    def channel(self, **kwargs: Any) -> AIChannel:
        channel = AIChannel("ai-1", provider=self.provider, **kwargs)
        self.kit.register_channel(channel)

        @self.kit.hook(HookTrigger.ON_TOOL_CALL, execution=HookExecution.ASYNC, name="spy")
        async def spy(event: ToolCallEvent, ctx: RoomContext) -> None:
            self.observed.append(event)

        return channel

    async def run(self, channel: AIChannel) -> list[AIToolResultPart]:
        room = await self.kit.create_room()
        self.room_id = room.id
        await self.kit.attach_channel(room.id, "ai-1")
        binding = ChannelBinding(channel_id="ai-1", room_id=room.id, channel_type=ChannelType.AI)
        self.last_run = await respond(
            channel,
            make_event(room_id=room.id, body="go", channel_id="sms-1"),
            binding,
            await self.kit._build_context(room.id),
        )
        return [
            part
            for message in self.provider.calls[-1].messages
            if isinstance(message.content, list)
            for part in message.content
            if isinstance(part, AIToolResultPart)
        ]


def _call(call_id: str = "c1", name: str = "t", **arguments: Any) -> AIToolCall:
    return AIToolCall(id=call_id, name=name, arguments=arguments)


@pytest.mark.parametrize("vision", [True, False], ids=["vision", "text-only"])
@pytest.mark.parametrize(
    ("value", "expected"),
    [*((value, json.dumps(value)) for value in VALUES), (_Tag("urgent"), "\"Tag('urgent')\"")],
    ids=["list-str", "list-dict", "dict", "none", "int", "own-repr"],
)
async def test_a_return_value_outside_the_contract_reaches_the_model_as_json(
    value: Any, expected: str, vision: bool, streaming: bool
) -> None:
    async def handler(name: str, arguments: dict[str, Any]) -> Any:
        return value

    round_ = _Round(_call(), streaming=streaming, vision=vision)
    parts = await round_.run(round_.channel(tools=[T], tool_handler=handler))

    assert [(p.result, p.is_error) for p in parts] == [(expected, False)]


@pytest.mark.parametrize(
    ("value", "expected"),
    [*((value, json.dumps(value)) for value in VALUES), (_Plain(), TYPE_FAILURE)],
    ids=["list-str", "list-dict", "dict", "none", "int", "no-value-text"],
)
async def test_a_realtime_call_reads_what_a_text_call_reads(value: Any, expected: str) -> None:
    async def handler(name: str, arguments: dict[str, Any]) -> Any:
        return value

    provider = MockRealtimeProvider()
    voice = RealtimeVoiceChannel(
        "rt",
        provider=provider,
        transport=MockRealtimeTransport(),
        tools=[{"name": "t", "description": "a tool", "parameters": SCHEMA}],
        tool_handler=handler,
    )
    kit = RoomKit()
    kit.register_channel(voice)
    room = await kit.create_room()
    await kit.attach_channel(room.id, "rt")
    session = await voice.start_session(room.id, "u1", "ws")

    await provider.simulate_tool_call(session, "c1", "t", {})
    await asyncio.sleep(0.05)

    assert provider.tool_results[0][2] == expected
    await kit.close()


async def test_a_realtime_call_a_hook_serves_is_reported_once() -> None:
    provider = MockRealtimeProvider()
    voice = RealtimeVoiceChannel(
        "rt",
        provider=provider,
        transport=MockRealtimeTransport(),
        tools=[{"name": "t", "description": "a tool", "parameters": SCHEMA}],
    )
    kit = RoomKit()
    kit.register_channel(voice)
    observed: list[ToolCallEvent] = []
    framework_events: list[Any] = []

    @kit.hook(HookTrigger.ON_TOOL_CALL, execution=HookExecution.SYNC, name="serve")
    async def serve(event: ToolCallEvent, ctx: RoomContext) -> HookResult:
        return HookResult(action="allow", metadata={"result": {"temp": 22}})

    @kit.hook(HookTrigger.ON_TOOL_CALL, execution=HookExecution.ASYNC, name="spy")
    async def spy(event: ToolCallEvent, ctx: RoomContext) -> None:
        observed.append(event)

    @kit.on("tool_call")
    async def count(event: Any) -> None:
        framework_events.append(event)

    room = await kit.create_room()
    await kit.attach_channel(room.id, "rt")
    session = await voice.start_session(room.id, "u1", "ws")

    await provider.simulate_tool_call(session, "c1", "t", {})
    await asyncio.sleep(0.05)

    assert provider.tool_results[0][2] == '{"temp": 22}'
    assert [(e.result, e.is_error) for e in observed] == [('{"temp": 22}', False)]
    assert len(framework_events) == 1
    await kit.close()


@pytest.mark.parametrize(
    ("make", "detail"),
    [
        (_Plain, _refused("_Plain")),
        (lambda: lambda: 1, _refused("function")),
        (lambda: _Money().__str__, _refused("method")),
        (lambda: [].append, _refused("builtin_function_or_method")),
        (lambda: int, _refused("type")),
        (lambda: json, _refused("module")),
        (lambda: {"rows": [1], "cursor": _Plain()}, _refused("_Plain")),
        # A handler's slip: Python's printing of it often names an address or
        # a path, and no answer comes of it (RMK-2299).
        (_fetch, _refused("coroutine", FORGOT_AWAIT)),
        (lambda: asyncio.ensure_future(_fetch()), _refused("Task", FORGOT_AWAIT)),
        (lambda: asyncio.get_running_loop().create_future(), _refused("Future", FORGOT_AWAIT)),
        (lambda: (n for n in [1]), _refused("generator")),
        (_rows, _refused("async_generator")),
        (threading.Lock, _refused("lock")),
        (threading.RLock, _refused("RLock")),
        (threading.Event, _refused("Event")),
        (threading.Condition, _refused("Condition")),
        (threading.Semaphore, _refused("Semaphore")),
        (asyncio.Lock, _refused("Lock")),
        (asyncio.Event, _refused("Event")),
        (asyncio.Condition, _refused("Condition")),
        # A subclass of a listed type is a slip too (asyncio.Semaphore's).
        (asyncio.BoundedSemaphore, _refused("BoundedSemaphore")),
        (lambda: functools.partial(len, "a"), _refused("partial")),
        (lambda: weakref.ref(_Plain), _refused("ReferenceType")),
        (lambda: weakref.proxy(_KEPT), _refused("ProxyType")),
        (lambda: _fetch.__code__, _refused("code")),
        (lambda: memoryview(b"abc"), _refused("memoryview")),  # bytes(view) reads
    ],
    ids=[
        "plain-object",
        "function",
        "method",
        "builtin-method",
        "class",
        "module",
        "nested",
        "coroutine",
        "task",
        "future",
        "generator",
        "async-generator",
        "thread-lock",
        "thread-rlock",
        "thread-event",
        "thread-condition",
        "thread-semaphore",
        "asyncio-lock",
        "asyncio-event",
        "asyncio-condition",
        "asyncio-bounded-semaphore",
        "partial",
        "weakref",
        "weak-proxy",
        "code",
        "memoryview",
    ],
)
async def test_a_value_with_no_value_text_fails_its_call_not_the_turn(
    make: Any, detail: str, streaming: bool
) -> None:
    """Python's printing of such a value is no answer: a plain object's names
    its address, a task's the path of its code (RFC §21.4). The value is
    refused as ``json`` refuses one it cannot serialize, and the model reads
    the call's failure; what the slip likely was reaches only the log and the
    observers."""
    made: list[Any] = []

    async def handler(name: str, arguments: dict[str, Any]) -> Any:
        made.append(value := make())
        return value

    round_ = _Round(_call(), streaming=streaming)
    [part] = await round_.run(round_.channel(tools=[T], tool_handler=handler))
    [value] = made
    await _settle(value)

    assert "at 0x" not in part.result
    assert str(value) not in part.result
    assert (part.result, part.is_error) == (TYPE_FAILURE, True)
    assert round_.last_run.text == "done"  # the turn goes on
    [report] = round_.observed
    assert report.error_detail == detail


@pytest.mark.parametrize(
    ("replacement", "read"),
    [
        ({"temp": 99}, ('{"temp": 99}', False)),
        (_Plain(), (TYPE_FAILURE, True)),
        (threading.Lock(), (TYPE_FAILURE, True)),  # a slip (RMK-2299)
    ],
    ids=["mapping", "no-value-text", "slip"],
)
async def test_a_hooks_replacement_outside_the_contract_does_not_fail_the_turn(
    replacement: Any, read: tuple[str, bool], streaming: bool
) -> None:
    ran: list[str] = []

    async def handler(name: str, arguments: dict[str, Any]) -> str:
        ran.append(name)
        return "ok"

    round_ = _Round(_call("c1"), _call("c2", "u"), streaming=streaming, vision=True)
    u = AITool(name="u", description="another tool", parameters=SCHEMA)
    channel = round_.channel(tools=[T, u], tool_handler=handler)

    @round_.kit.hook(HookTrigger.ON_TOOL_CALL, execution=HookExecution.SYNC, name="rewrite")
    async def rewrite(event: ToolCallEvent, ctx: RoomContext) -> HookResult:
        if event.name == "t":
            return HookResult(action="allow", metadata={"result": replacement})
        return HookResult.allow()

    parts = await round_.run(channel)

    assert {p.tool_call_id: (p.result, p.is_error) for p in parts} == {
        "c1": read,
        "c2": ("ok", False),
    }
    assert ran == ["t", "u"]
    assert round_.last_run.text == "done"


async def test_a_declared_tool_nothing_serves_fails_once(streaming: bool) -> None:
    round_ = _Round(_call(), streaming=streaming)
    channel = round_.channel(tools=[T])

    @round_.kit.hook(HookTrigger.ON_TOOL_CALL, execution=HookExecution.SYNC, name="look")
    async def look(event: ToolCallEvent, ctx: RoomContext) -> HookResult:
        round_.hook_saw.append(event.result)
        return HookResult.allow()

    parts = await round_.run(channel)

    assert round_.hook_saw == [None]  # the hooks' chance to serve it
    assert [(json.loads(p.result), p.is_error) for p in parts] == [
        ({"error": "No handler for tool t"}, True)
    ]
    assert [e.is_error for e in round_.observed] == [True]


async def test_a_hook_serves_a_declared_tool_nothing_else_serves(streaming: bool) -> None:
    round_ = _Round(_call(), streaming=streaming)
    channel = round_.channel(tools=[T])

    @round_.kit.hook(HookTrigger.ON_TOOL_CALL, execution=HookExecution.SYNC, name="serve")
    async def serve(event: ToolCallEvent, ctx: RoomContext) -> HookResult:
        round_.hook_saw.append(event.result)
        if event.result is None:
            return HookResult(action="allow", metadata={"result": {"temp": 22}})
        return HookResult.allow()

    parts = await round_.run(channel)

    assert round_.hook_saw == [None]
    assert [(p.result, p.is_error) for p in parts] == [('{"temp": 22}', False)]
    # The observers see the result the model reads, once.
    assert [(e.result, e.is_error) for e in round_.observed] == [('{"temp": 22}', False)]


async def test_the_channels_own_outcomes_are_refusals_no_sync_hook_serves(
    streaming: bool,
) -> None:
    """A repeat the guard stops, and a tool outside the turn's toolset: here
    ``activate_skill`` on a channel with no skills, which serves no such tool
    and so refuses it as undeclared (RMK-294, RFC §21.1)."""

    async def handler(name: str, arguments: dict[str, Any]) -> str:
        return "ok"

    same = [_call(f"c{i}", x=1) for i in range(3)]
    unavailable = AIToolCall(id="c3", name="activate_skill", arguments={"name": "payments"})
    round_ = _Round(*same, unavailable, streaming=streaming)
    channel = round_.channel(tools=[T], tool_handler=handler)

    @round_.kit.hook(HookTrigger.ON_TOOL_CALL, execution=HookExecution.SYNC, name="look")
    async def look(event: ToolCallEvent, ctx: RoomContext) -> HookResult:
        round_.hook_saw.append(event.tool_call_id)
        return HookResult.allow()

    parts = {p.tool_call_id: p for p in await round_.run(channel)}

    assert [parts[c].is_error for c in ("c0", "c1", "c2", "c3")] == [False, False, True, True]
    assert "already called" in parts["c2"].result
    assert "not declared" in parts["c3"].result
    assert sorted(round_.hook_saw) == ["c0", "c1"]
    observed = {e.tool_call_id: e.is_error for e in round_.observed}
    assert observed == {"c0": False, "c1": False, "c2": True, "c3": True}
    assert [c.failed for c in round_.last_run.calls] == [False, False, True, True]


async def test_a_human_input_timeout_is_a_refusal_through_the_loop(streaming: bool) -> None:
    ask = AITool(name="ask", description="Ask the user", parameters=SCHEMA)
    human = HumanInputToolHandler(tool_names={"ask"}, timeout=0.01, tool_definitions=[ask])
    round_ = _Round(_call("c1", "ask"), streaming=streaming)
    channel = round_.channel(human_input_handler=human)

    parts = await round_.run(channel)

    assert [p.is_error for p in parts] == [True]
    assert "timed out" in json.loads(parts[0].result)["error"]
    assert [e.is_error for e in round_.observed] == [True]


async def test_a_tool_object_chain_that_answers_unknown_served_nothing(
    streaming: bool,
) -> None:
    """A Tool object serves its own tool: another declared tool gets its
    ``Unknown tool`` answer, the one a composition passes a call on for, so
    the call reaches the hooks empty and fails once."""
    round_ = _Round(_call("c1", "weather"), streaming=streaming)
    weather = AITool(name="weather", description="The weather", parameters=SCHEMA)
    channel = round_.channel(tools=[ListWebcamsTool(), weather])

    @round_.kit.hook(HookTrigger.ON_TOOL_CALL, execution=HookExecution.SYNC, name="look")
    async def look(event: ToolCallEvent, ctx: RoomContext) -> HookResult:
        round_.hook_saw.append(event.result)
        return HookResult.allow()

    parts = await round_.run(channel)

    assert round_.hook_saw == [None]
    assert [(json.loads(p.result), p.is_error) for p in parts] == [
        ({"error": "No handler for tool weather"}, True)
    ]
    assert [e.is_error for e in round_.observed] == [True]


@pytest.mark.parametrize("first_screen", [True, False], ids=["screen-first", "webcams-first"])
async def test_composed_vision_tools_reach_each_their_own_call(first_screen: bool) -> None:
    """``compose_tool_handlers`` passes a call on when a tool declines it
    (``UnservedToolCallError``): ``list_webcams`` is served whichever tool
    comes first."""
    screen, webcams = DescribeScreenTool(MockVisionProvider()), ListWebcamsTool()
    _, handler = extract_tools([screen, webcams] if first_screen else [webcams, screen])

    answer = await handler("list_webcams", {})

    assert not is_unknown_tool_answer(answer)
    assert answer == await webcams.handler("list_webcams", {})


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ({"city": "Montréal"}, '{"city": "Montréal"}'),
        ([], "[]"),
        ({1, 2}, "[1, 2]"),
        (b"abc", '"abc"'),
        (_Point(x=1, y=2), '{"x": 1, "y": 2}'),
        (_Pair(1, "b"), '{"a": 1, "b": "b"}'),
        # A text of its own: a __str__ or a __repr__ not taken from object.
        (datetime(2026, 11, 27, 8, 0), '"2026-11-27 08:00:00"'),
        (Decimal("1.5"), '"1.5"'),
        (UUID(int=1), '"00000000-0000-0000-0000-000000000001"'),
        ({"price": _Money()}, '{"price": "12.50 CAD"}'),
        (PurePosixPath("/srv/report.pdf"), '"/srv/report.pdf"'),  # PurePath's __str__
        (SimpleNamespace(a=1), '"namespace(a=1)"'),
        ({"tag": _Tag("urgent")}, '{"tag": "Tag(\'urgent\')"}'),
        (1 + 2j, '"(1+2j)"'),
        (range(3), '"range(0, 3)"'),
        (re.compile("a"), "\"re.compile('a')\""),
        (_Row(a=1), '"_Row(a=1)"'),
    ],
    ids=[
        "unicode",
        "empty-list",
        "set",
        "bytes",
        "pydantic",
        "dataclass",
        "datetime",
        "decimal",
        "uuid",
        "own-str",
        "inherited-str",
        "namespace",
        "own-repr",
        "complex",
        "range",
        "pattern",
        "inherited-repr",
    ],
)
def test_a_value_json_does_not_know_is_serialized_not_printed(value: Any, expected: str) -> None:
    assert as_tool_result(value) == expected


def test_content_parts_given_as_mappings_stay_content_parts() -> None:
    parts = as_tool_result(
        [
            {"type": "text", "text": "a screenshot"},
            {"type": "image", "url": "data:image/png;base64,AAAA"},
        ]
    )

    assert isinstance(parts, list)
    assert [type(p) for p in parts] == [AITextPart, AIImagePart]


def test_a_list_of_plain_mappings_is_json() -> None:
    assert as_tool_result([{"id": 1}]) == '[{"id": 1}]'


class TestResultParts:
    """A result of text and images, for a model that reads them (RFC §21.5)."""

    IMAGE = AIImagePart(url="data:image/png;base64,AAAA", mime_type="image/png")

    def test_holds_image_tells_a_result_with_an_image(self) -> None:
        from roomkit.tools.result import holds_image

        assert holds_image([AITextPart(text="a"), self.IMAGE])
        assert not holds_image([AITextPart(text="a")])
        assert not holds_image("text")

    def test_parts_within_the_bound_are_kept_whole(self) -> None:
        from roomkit.tools.result import bounded_parts

        parts = [AITextPart(text="short"), self.IMAGE, AITextPart(text="tail")]
        assert bounded_parts(parts, 100, "look") == parts

    def test_the_text_past_the_bound_is_cut_and_the_images_kept_in_place(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        from roomkit.tools.result import bounded_parts

        parts = [
            AITextPart(text="x" * 60),
            self.IMAGE,
            AITextPart(text="y" * 100),
            self.IMAGE,
            AITextPart(text="dropped"),
        ]
        with caplog.at_level("WARNING"):
            kept = bounded_parts(parts, 100, "look")

        assert kept[0] == parts[0]
        assert kept[1] == self.IMAGE
        assert isinstance(kept[2], AITextPart)
        assert len(kept[2].text) == 40
        assert kept[3:] == [self.IMAGE]
        assert sum(len(p.text) for p in kept if isinstance(p, AITextPart)) <= 100
        assert caplog.text.count("truncated") == 1
