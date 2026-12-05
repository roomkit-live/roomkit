"""A channel's parse or answer holding a member of another type than it
takes, set past its model's check: refused where the channel hands it over,
as the store refuses it, naming the member and never its value (RFC §5.4)."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import pytest

from roomkit import RoomKit
from roomkit.models.channel import ChannelBinding, ChannelOutput
from roomkit.models.context import RoomContext
from roomkit.models.delivery import InboundMessage
from roomkit.models.enums import EventType, HookTrigger
from roomkit.models.event import EventSource, RoomEvent, TextContent
from roomkit.models.framework_event import FrameworkEvent
from roomkit.models.hook import HookResult
from tests.test_framework import SimpleChannel

_SECRET = "s3cr3t-value"
_REFUSAL = (
    "channel data's key \"thread_id\" is its member's, which takes a text or null, not an object"
)


def _mistyped(event: RoomEvent) -> RoomEvent:
    event.channel_data.thread_id = {"token": _SECRET}  # type: ignore[assignment]
    return event


def _reply(event: RoomEvent, channel: SimpleChannel) -> RoomEvent:
    source = EventSource(channel_id=channel.channel_id, channel_type=channel.channel_type)
    reply = RoomEvent(room_id=event.room_id, source=source, content=TextContent(body="reply"))
    return _mistyped(reply)


class _Parser(SimpleChannel):
    async def handle_inbound(self, message: InboundMessage, context: RoomContext) -> RoomEvent:
        return _mistyped(await super().handle_inbound(message, context))


class _AnswersItsEvent(SimpleChannel):
    async def on_event(
        self, event: RoomEvent, binding: ChannelBinding, context: RoomContext
    ) -> ChannelOutput:
        if event.source.channel_id == self.channel_id:
            return ChannelOutput.empty()
        return ChannelOutput(responded=True, response_events=[_reply(event, self)])


class _AnswersItsDelivery(SimpleChannel):
    async def deliver(
        self, event: RoomEvent, binding: ChannelBinding, context: RoomContext
    ) -> ChannelOutput:
        await super().deliver(event, binding, context)
        return ChannelOutput(responded=True, response_events=[_reply(event, self)])


class _AnswersItsDeliveryWithUpdates(_AnswersItsDelivery):
    async def deliver(
        self, event: RoomEvent, binding: ChannelBinding, context: RoomContext
    ) -> ChannelOutput:
        output = await super().deliver(event, binding, context)
        return output.model_copy(update={"metadata_updates": {"refused_answer_wrote": True}})


async def _room(sender: SimpleChannel, peer: SimpleChannel) -> tuple[RoomKit, list[str]]:
    """A room of *sender* and *peer*, and the channels whose events its
    BEFORE_BROADCAST hook saw."""
    kit = RoomKit()
    for channel in (sender, peer):
        kit.register_channel(channel)
    await kit.create_room(room_id="r1")
    for channel in (sender, peer):
        await kit.attach_channel("r1", channel.channel_id)
    seen: list[str] = []

    @kit.hook(HookTrigger.BEFORE_BROADCAST, name="seen")
    async def record(event: RoomEvent, ctx: RoomContext) -> HookResult:
        seen.append(event.source.channel_id)
        return HookResult.allow()

    return kit, seen


def _message() -> InboundMessage:
    return InboundMessage(channel_id="sms1", sender_id="u1", content=TextContent(body="hi"))


async def _messages(kit: RoomKit) -> list[tuple[str, str | None]]:
    stored = await kit.store.list_events("r1")
    return [
        (event.source.channel_id, getattr(event.content, "body", None))
        for event in stored
        if event.type == EventType.MESSAGE
    ]


async def test_a_parsed_event_holding_a_mistyped_member_is_refused_before_any_hook(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The event a channel's parse built is refused at once, in the store's
    words: no identity resolver or hook reads it, nothing is stored or
    delivered (RFC §5.4, §10.1)."""
    caplog.set_level(logging.DEBUG)
    peer = SimpleChannel("ws1")
    kit, seen = await _room(_Parser("sms1"), peer)

    with pytest.raises(ValueError) as refused:
        await kit.process_inbound(_message(), room_id="r1")

    messages = await _messages(kit)
    await kit.close()
    assert (str(refused.value), seen, messages, peer.delivered) == (_REFUSAL, [], [], [])
    assert _SECRET not in caplog.text


@pytest.mark.parametrize(
    ("answering", "delivered"),
    [(_AnswersItsEvent, []), (_AnswersItsDelivery, ["hi"])],
    ids=["on_event", "deliver"],
)
async def test_an_answer_holding_a_mistyped_member_fails_its_channel_s_delivery(
    answering: type[SimpleChannel], delivered: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    """A channel's answer to an event, from its ``on_event`` or its
    ``deliver``, holding such a member fails that channel's delivery in the
    store's words: the reaction is dropped before the event reaches the
    channel; a delivery's answer once it reached it (RFC §5.4)."""
    caplog.set_level(logging.DEBUG)
    peer = answering("ws1")
    kit, _ = await _room(SimpleChannel("sms1"), peer)

    result = await kit.process_inbound(_message(), room_id="r1")

    messages = await _messages(kit)
    await kit.close()
    failed = result.delivery_results["ws1"]
    assert failed.error is not None
    assert (failed.status, failed.error.code, failed.error.message) == (
        "failed",
        "ValueError",
        _REFUSAL,
    )
    assert messages == [("sms1", "hi")]
    assert [getattr(event.content, "body", None) for event in peer.delivered] == delivered
    assert _SECRET not in caplog.text


async def test_a_delivery_s_refused_answer_never_opens_its_channel_s_breaker() -> None:
    """The channel delivered each event before its answer was refused: its
    circuit breaker counts the deliveries, so the next ones go on failing
    with the refusal, never with ``circuit_breaker_open``."""
    kit, _ = await _room(SimpleChannel("sms1"), _AnswersItsDelivery("ws1"))

    failures = []
    for index in range(7):
        message = InboundMessage(
            channel_id="sms1", sender_id="u1", content=TextContent(body=f"m{index}")
        )
        result = await kit.process_inbound(message, room_id="r1")
        error = result.delivery_results["ws1"].error
        failures.append(None if error is None else (error.code, error.message))

    await kit.close()
    assert failures == [("ValueError", _REFUSAL)] * 7


async def test_a_delivery_s_refused_answer_is_announced_failed_alone_and_kept_out() -> None:
    """Nothing of a refused answer's output is kept: its delivery is
    announced failed, never succeeded too, it counts once in the broadcast,
    and its metadata updates reach no room."""
    kit, _ = await _room(SimpleChannel("sms1"), _AnswersItsDeliveryWithUpdates("ws1"))
    announced: list[tuple[str, str | None, Any]] = []
    failed = asyncio.Event()
    for name in ("delivery_succeeded", "delivery_failed", "broadcast_partial_failure"):

        @kit.on(name)
        async def note(event: FrameworkEvent, name: str = name) -> None:
            announced.append((name, event.channel_id, (event.data or {}).get("total")))
            if name == "delivery_failed":
                failed.set()

    await kit.process_inbound(_message(), room_id="r1")
    # The failure is announced last: once it is, nothing else of it comes.
    await asyncio.wait_for(failed.wait(), 2)

    room = await kit.get_room("r1")
    await kit.close()
    assert sorted(announced) == [
        ("broadcast_partial_failure", None, 1),
        ("delivery_failed", "ws1", None),
    ]
    assert "refused_answer_wrote" not in room.metadata
