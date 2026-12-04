"""How a turn ends, the same on every door that runs one (RMK-497, RFC §6.4,
§12.2 step 13s, §23.3).

A turn cancelled from outside records ``cancelled`` as one its reader
stopped does; a delegated turn's failure is reported, scoped and logged as a
room turn's; the error a caller reads, a kit that closes and a reasoning
backend's failure follow one rule whichever door the turn came through. How
a turn ended by its own loop reads on each door (pass 1, regenerate, the
caller's ``turns``) is in tests/orchestration/test_turn_end_on_every_door.py.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from typing import Any

import pytest

from roomkit import HookExecution, HookTrigger, RoomKit
from roomkit.channels.agent import Agent
from roomkit.channels.base import Channel
from roomkit.channels.realtime_voice import RealtimeVoiceChannel
from roomkit.core.exceptions import KitClosedError
from roomkit.models.channel import ChannelBinding, ChannelOutput
from roomkit.models.context import RoomContext
from roomkit.models.delivery import InboundMessage
from roomkit.models.enums import ChannelCategory, ChannelType, EventType
from roomkit.models.event import RoomEvent, TextContent
from roomkit.orchestration._background import start_background_run
from roomkit.providers.ai.base import (
    AIContext,
    AIResponse,
    AITool,
    AIToolCall,
    ProviderError,
    StreamEvent,
    StreamTextDelta,
)
from roomkit.providers.ai.mock import MockAIProvider
from roomkit.tasks.delegate import DelegateHandler
from roomkit.voice.realtime.mock import MockRealtimeProvider, MockRealtimeTransport
from roomkit.voice.realtime.reasoning import (
    AgentReasoningBackend,
    ReasoningBackend,
    ReasoningCutShortError,
    ReasoningOutput,
    ReasoningRequest,
)
from tests.test_framework import SimpleChannel
from tests.turn_readers import RendersStreams, first_text_read

LOOKUP = AITool(name="lookup", description="Look up", parameters={"type": "object"})


class _Slow(MockAIProvider):
    """Streams the start of an answer, then waits for the rest."""

    def __init__(self) -> None:
        super().__init__(streaming=True)

    async def generate_structured_stream(self, context: AIContext) -> AsyncIterator[StreamEvent]:
        for word in ("The ", "partial "):
            yield StreamTextDelta(text=word)
        await asyncio.sleep(5)
        yield StreamTextDelta(text="rest.")


class _ToolRound(MockAIProvider):
    """Says it is checking and calls a tool: its text is written at the
    call's boundary, before the tool runs."""

    def __init__(self) -> None:
        super().__init__(streaming=True)

    async def generate(self, context: AIContext) -> AIResponse:
        self.calls.append(context)
        if len(self.calls) == 1:
            call = AIToolCall(id="c1", name="lookup", arguments={})
            return AIResponse(content="Checking.", finish_reason="tool_calls", tool_calls=[call])
        return AIResponse(content="The answer.")


async def _kit(phase: str, monkeypatch: pytest.MonkeyPatch) -> tuple[RoomKit, asyncio.Event]:
    """A room whose worker is cut while it streams text, or while a tool runs;
    the event says the cut may come. Mid-text, that is once the turn's reader
    read its first text, where the turn began (RFC §12.2 step 13s): a
    delegated turn's reader hands it to no channel, so the reader is watched
    on every door. Mid-tool, the tool runs once the reader read the call's
    start (RFC §10.6.4)."""
    running = asyncio.Event()

    async def slow_tool(name: str, arguments: dict[str, Any]) -> str:
        running.set()
        await asyncio.sleep(5)
        return "found"

    if phase == "text":
        worker = Agent("worker", provider=_Slow())
        started = first_text_read(monkeypatch)
    else:
        worker = Agent("worker", provider=_ToolRound(), tools=[LOOKUP], tool_handler=slow_tool)
        started = running
    kit = RoomKit()
    kit.register_channel(SimpleChannel("tx"))
    kit.register_channel(worker)
    await kit.create_room(room_id="r")
    await kit.attach_channel("r", "tx")
    return kit, started


async def _worker_rows(kit: RoomKit, room_id: str) -> list[Any]:
    return [
        event.metadata.get("loop_end_reason")
        for event in await kit.store.list_events(room_id)
        if event.type == EventType.MESSAGE and event.source.channel_id == "worker"
    ]


async def _room_cancelled(kit: RoomKit, started: asyncio.Event) -> tuple[str, Any]:
    await kit.attach_channel("r", "worker", category=ChannelCategory.INTELLIGENCE)
    message = InboundMessage(channel_id="tx", sender_id="u", content=TextContent(body="Go."))
    result = await kit.process_inbound(message, defer_delivery=True)
    await started.wait()
    assert result.delivery is not None
    final = await result.delivery.cancel()
    return "r", dict(final.response_metadata).get("turns")


async def _delegate_cancelled(kit: RoomKit, started: asyncio.Event) -> tuple[str, Any]:
    rooms: list[str] = []

    @kit.hook(HookTrigger.ON_TASK_COMPLETED, execution=HookExecution.ASYNC)
    async def done(event: Any, context: Any) -> None:
        rooms.append(event.metadata["child_room_id"])

    delegation = asyncio.ensure_future(kit.delegate("r", "worker", "Go.", wait=True))
    await started.wait()
    delegation.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await delegation
    for _ in range(100):
        if rooms:
            break
        await asyncio.sleep(0.01)
    return rooms[0], None


async def _task_cancelled(kit: RoomKit, started: asyncio.Event) -> tuple[str, Any]:
    task = await kit.delegate("r", "worker", "Go.")
    await started.wait()
    await kit.task_runner.cancel(task.id)
    await asyncio.sleep(0.05)
    return task.child_room_id, None


@pytest.mark.parametrize("phase", ["text", "tool"], ids=["mid-text", "mid-tool"])
@pytest.mark.parametrize(
    "door",
    [_room_cancelled, _delegate_cancelled, _task_cancelled],
    ids=["room", "delegate", "task-runner"],
)
async def test_a_turn_cancelled_from_outside_records_cancelled(
    door: Any, phase: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its kept text says the turn ended ``cancelled``, whether the cancel
    came while text streamed or while a tool ran after the text was written
    at the call's boundary."""
    kit, started = await _kit(phase, monkeypatch)

    room_id, turns = await door(kit, started)
    rows = await _worker_rows(kit, room_id)
    await kit.close()

    assert rows == ["cancelled"]
    if door is _room_cancelled:
        assert turns == {"worker": {"loop_end_reason": "cancelled"}}


class _FailsAfterARound(MockAIProvider):
    """Calls a tool, then fails: a streamed turn interrupted after a round."""

    async def generate(self, context: AIContext) -> AIResponse:
        self.calls.append(context)
        if len(self.calls) % 2 == 1:
            call = AIToolCall(id=f"c{len(self.calls)}", name="lookup", arguments={})
            return AIResponse(content="Checking.", finish_reason="tool_calls", tool_calls=[call])
        raise ProviderError("upstream 400", provider="mock", status_code=400)


async def _found(name: str, arguments: dict[str, Any]) -> str:
    return "found"


def _failing_worker() -> Agent:
    provider = _FailsAfterARound(streaming=True)
    return Agent("worker", provider=provider, tools=[LOOKUP], tool_handler=_found)


@pytest.mark.parametrize("shared", [False, True], ids=["trace", "shared"])
async def test_a_delegated_turn_s_failure_is_reported_in_the_turn_s_scope(shared: bool) -> None:
    kit = RoomKit()
    kit.register_channel(SimpleChannel("sms"))
    kit.register_channel(_failing_worker())
    await kit.create_room(room_id="r")
    await kit.attach_channel("r", "sms")
    errors: list[Any] = []

    @kit.hook(HookTrigger.ON_ERROR, execution=HookExecution.ASYNC)
    async def on_error(event: Any, context: Any) -> None:
        errors.append(event)

    await kit.delegate(
        "r", "worker", "Find it.", wait=True, share_channels=["sms"] if shared else None
    )
    for _ in range(100):
        if errors:
            break
        await asyncio.sleep(0.01)
    await kit.close()

    [error] = errors
    assert (error.metadata["error_category"], error.chain_depth) == ("streaming", 1)
    assert error.correlation_id is not None


class _BufferedFails(Channel):
    """An intelligence channel whose buffered reply carries an error."""

    channel_type = ChannelType.AI
    category = ChannelCategory.INTELLIGENCE

    async def handle_inbound(self, message: Any, context: RoomContext) -> RoomEvent:
        raise NotImplementedError

    async def deliver(
        self, event: RoomEvent, binding: ChannelBinding, context: RoomContext
    ) -> ChannelOutput:
        return ChannelOutput.empty()

    async def on_event(
        self, event: RoomEvent, binding: ChannelBinding, context: RoomContext
    ) -> ChannelOutput:
        return ChannelOutput(responded=True, error=RuntimeError("buffered boom"))


@pytest.mark.parametrize("door", ["inbound", "regenerate"])
async def test_the_buffered_failure_is_the_error_a_caller_reads_on_every_door(door: str) -> None:
    """A buffered agent and a streamed one fail together: the caller reads
    the buffered failure, the cascade's first (RFC §10.1 step 18)."""
    kit = RoomKit()
    kit.register_channel(SimpleChannel("sms"))
    kit.register_channel(_BufferedFails("buffered"))
    kit.register_channel(_failing_worker())
    await kit.create_room(room_id="r")
    for channel_id in ("sms", "buffered", "worker"):
        category = ChannelCategory.TRANSPORT if channel_id == "sms" else None
        await kit.attach_channel("r", channel_id, category=category)
    message = InboundMessage(channel_id="sms", sender_id="u", content=TextContent(body="Go."))
    result = await kit.process_inbound(message)
    if door == "regenerate":
        result = await kit.regenerate_response("r")
    await kit.close()

    assert repr(result.error) == "RuntimeError('buffered boom')"


class _NoAnswerFails(_BufferedFails):
    """A buffered reply that did not respond and carries why (a runner's shape)."""

    async def on_event(
        self, event: RoomEvent, binding: ChannelBinding, context: RoomContext
    ) -> ChannelOutput:
        return ChannelOutput(responded=False, error=RuntimeError("producer failed"))


@pytest.mark.parametrize("shared", [False, True], ids=["trace", "shared"])
async def test_a_delegated_reply_that_did_not_respond_fails_the_task_with_its_error(
    shared: bool,
) -> None:
    kit = RoomKit()
    kit.register_channel(SimpleChannel("sms"))
    kit.register_channel(_NoAnswerFails("worker"))
    await kit.create_room(room_id="r")
    await kit.attach_channel("r", "sms")

    task = await kit.delegate(
        "r", "worker", "Go.", wait=True, share_channels=["sms"] if shared else None
    )
    await kit.close()

    assert task.result is not None
    assert (str(task.result.status), task.result.error) == ("failed", "producer failed")


async def _never() -> None:
    return None


@pytest.mark.parametrize(
    "door",
    [
        lambda kit: kit.delegate("r", "worker", "Go."),
        lambda kit: kit.delegate("r", "worker", "Go.", wait=True),
        lambda kit: asyncio.sleep(0, start_background_run(kit, _never())),
    ],
    ids=["delegate", "delegate-inline", "strategy-run"],
)
async def test_nothing_starts_a_worker_s_turn_on_a_closing_kit(door: Any) -> None:
    kit = RoomKit()
    kit.register_channel(SimpleChannel("sms"))
    kit.register_channel(Agent("worker", provider=MockAIProvider(responses=["done"])))
    await kit.create_room(room_id="r")
    await kit.attach_channel("r", "sms")
    kit._closed = True  # the kit's close has started

    with pytest.raises(KitClosedError, match="The kit is closing"):
        await door(kit)
    kit._closed = False
    await kit.close()


async def _backend_turn(kit: RoomKit) -> None:
    provider = MockRealtimeProvider(full_duplex=True)
    backend = AgentReasoningBackend(Agent("reasoner", provider=_FailsAfterARound(streaming=True)))
    channel = RealtimeVoiceChannel(
        "rt",
        provider=provider,
        transport=MockRealtimeTransport(),
        tools=[{"name": "lookup", "description": "Look up", "parameters": {"type": "object"}}],
        tool_handler=_found,
        reasoning_backend=backend,
        reasoning_timeout_s=5.0,
    )
    kit.register_channel(channel)
    await kit.attach_channel("r", "rt")
    session = await channel.start_session("r", "u", "ws")
    await provider.simulate_transcription(session, "What is my balance?", "user", False)
    await provider.simulate_delegation(session, "d1", "integrator")


async def _room_turn(kit: RoomKit) -> None:
    kit.register_channel(_failing_worker())
    await kit.attach_channel("r", "worker", category=ChannelCategory.INTELLIGENCE)
    message = InboundMessage(channel_id="sms", sender_id="u", content=TextContent(body="Go."))
    await kit.process_inbound(message)


@pytest.mark.parametrize("door", [_backend_turn, _room_turn], ids=["reasoning-backend", "room"])
async def test_a_failed_turn_fires_on_error_once_on_every_door(door: Any) -> None:
    """A reasoning backend's failed turn is answered by its spoken fallback
    and, as a room turn's, reported to ON_ERROR (RFC §12.4.1)."""
    kit = RoomKit()
    kit.register_channel(SimpleChannel("sms"))
    await kit.create_room(room_id="r")
    await kit.attach_channel("r", "sms")
    errors: list[Any] = []

    @kit.hook(HookTrigger.ON_ERROR, execution=HookExecution.ASYNC)
    async def on_error(event: Any, context: Any) -> None:
        errors.append(event.metadata["error_type"])

    await door(kit)
    for _ in range(100):
        if errors:
            break
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)
    await kit.close()

    assert errors == ["ProviderError"]


class _CutShort(ReasoningBackend):
    """A backend whose turn its round cap cut: an expected end, no error."""

    async def run(self, request: ReasoningRequest) -> AsyncIterator[ReasoningOutput]:
        raise ReasoningCutShortError(request.delegation_id, "max_rounds")
        yield  # pragma: no cover


async def test_a_backend_turn_its_cap_cut_is_answered_but_not_reported_as_an_error() -> None:
    provider = MockRealtimeProvider(full_duplex=True)
    channel = RealtimeVoiceChannel(
        "rt", provider=provider, transport=MockRealtimeTransport(), reasoning_backend=_CutShort()
    )
    kit = RoomKit()
    kit.register_channel(channel)
    await kit.create_room(room_id="r")
    await kit.attach_channel("r", "rt")
    errors: list[Any] = []

    @kit.hook(HookTrigger.ON_ERROR, execution=HookExecution.ASYNC)
    async def on_error(event: Any, context: Any) -> None:
        errors.append(event)

    session = await channel.start_session("r", "u", "ws")
    await provider.simulate_transcription(session, "What is my balance?", "user", False)
    await provider.simulate_delegation(session, "d1", "integrator")
    for _ in range(100):
        if provider.delegation_outputs:
            break
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)
    await kit.close()

    assert [text for _, _, text, _ in provider.delegation_outputs] == [
        "The delegated work could not be completed."
    ]
    assert errors == []


class _Streams(SimpleChannel):
    """A transport that streams what it is handed."""

    @property
    def supports_streaming_delivery(self) -> bool:
        return True

    async def deliver_stream(
        self,
        text_stream: AsyncIterator[Any],
        event: RoomEvent,
        binding: ChannelBinding,
        context: RoomContext,
    ) -> ChannelOutput:
        async for _ in text_stream:
            pass
        return ChannelOutput.empty()


@pytest.mark.parametrize("shared", [False, True], ids=["trace", "streamed-shared"])
async def test_a_delegated_turn_s_failure_is_logged_once(
    shared: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """The task logs its turn's failure; a shared transport that streamed the
    turn adds no line of its own (RFC §15.2). A room turn streamed to a live
    target keeps its one line (RMK-403)."""
    kit = RoomKit()
    kit.register_channel(_Streams("tx"))
    kit.register_channel(_failing_worker())
    await kit.create_room(room_id="r")
    await kit.attach_channel("r", "tx")

    with caplog.at_level(logging.WARNING, logger="roomkit"):
        await kit.delegate(
            "r", "worker", "Go.", wait=True, share_channels=["tx"] if shared else None
        )
    await kit.close()

    lines = [r for r in caplog.records if r.name.startswith("roomkit")]
    assert [r.name for r in lines] == ["roomkit.tasks"]


class _First(Agent):
    """An agent whose turn returns first: *returned* is set once it has."""

    def __init__(self, *args: Any, returned: asyncio.Event, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.returned = returned

    async def on_event(
        self, event: RoomEvent, binding: ChannelBinding, context: RoomContext
    ) -> ChannelOutput:
        output = await super().on_event(event, binding, context)
        self.returned.set()
        return output


class _Late(Agent):
    """An agent whose turn returns once *after* is set: after another's."""

    def __init__(self, *args: Any, after: asyncio.Event, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.after = after

    async def on_event(
        self, event: RoomEvent, binding: ChannelBinding, context: RoomContext
    ) -> ChannelOutput:
        await self.after.wait()
        return await super().on_event(event, binding, context)


async def test_a_cancelled_read_keeps_the_turns_of_the_streams_read_before() -> None:
    """Two agents answer, their streams read in the order their turns
    returned (RFC §10.1 step 14): the read is cancelled during the second's
    stream, once the first's answer is stored. The caller's ``turns`` hold
    both, the first completed, the second cancelled."""
    fast_returned = asyncio.Event()
    kit = RoomKit()
    transport = RendersStreams("tx")
    kit.register_channel(transport)
    kit.register_channel(
        _First(
            "fast",
            provider=MockAIProvider(responses=["done"], streaming=True),
            returned=fast_returned,
        )
    )
    kit.register_channel(_Late("slow", provider=_Slow(), after=fast_returned))
    await kit.create_room(room_id="r")
    await kit.attach_channel("r", "tx")
    for agent_id in ("fast", "slow"):
        await kit.attach_channel("r", agent_id, category=ChannelCategory.INTELLIGENCE)
    message = InboundMessage(channel_id="tx", sender_id="u", content=TextContent(body="Go."))
    result = await kit.process_inbound(message, defer_delivery=True)
    # The second's turn began once the transport rendering it was handed its
    # first text (RFC §12.2 step 13s): the first's stream, read before it,
    # was read to its end and its answer stored.
    await transport.reading("slow").wait()
    assert result.delivery is not None
    final = await result.delivery.cancel()
    await kit.close()

    turns = dict(final.response_metadata)["turns"]
    assert {agent: entry["loop_end_reason"] for agent, entry in turns.items()} == {
        "fast": "completed",
        "slow": "cancelled",
    }


async def test_the_delegate_task_tool_starts_nothing_on_a_closing_kit() -> None:
    kit = RoomKit()
    kit.register_channel(SimpleChannel("sms"))
    kit.register_channel(Agent("worker", provider=MockAIProvider(responses=["done"])))
    await kit.create_room(room_id="r")
    await kit.attach_channel("r", "sms")
    kit._closed = True  # the kit's close has started

    with pytest.raises(KitClosedError, match="The kit is closing"):
        await DelegateHandler(kit).handle("r", "caller", {"agent": "worker", "task": "Go."})
    kit._closed = False
    await kit.close()
