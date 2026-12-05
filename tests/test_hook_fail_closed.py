"""Per-hook fail-closed (RFC §9.3): a content check never lets an unchecked payload out."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from uuid import uuid4

import pytest

from roomkit import RoomKit
from roomkit.core.hooks import HookEngine, HookRegistration
from roomkit.models.context import RoomContext
from roomkit.models.delivery import InboundMessage
from roomkit.models.enums import EventStatus, HookExecution, HookTrigger
from roomkit.models.event import RoomEvent, TextContent, ToolCallContent
from roomkit.models.framework_event import FrameworkEvent
from roomkit.models.hook import HookResult, InjectedEvent
from roomkit.models.room import Room
from roomkit.models.store_filter import EventFilter
from roomkit.models.task import Observation, Task
from tests.conftest import make_event
from tests.test_framework import SimpleChannel


def _ctx() -> RoomContext:
    return RoomContext(room=Room(id="r1"))


async def _slow(event: RoomEvent, ctx: RoomContext) -> HookResult:
    await asyncio.sleep(1)
    return HookResult.allow()


async def _raises(event: RoomEvent, ctx: RoomContext) -> HookResult:
    raise RuntimeError("scanner down")


async def _not_a_result(event: RoomEvent, ctx: RoomContext) -> HookResult:
    return "allow"  # type: ignore[return-value]


async def _modify_with_string(event: RoomEvent, ctx: RoomContext) -> HookResult:
    return HookResult.modify("redacted")  # type: ignore[arg-type]


# What a store refuses for a thread id an assignment set to a number (RFC §5.4).
_MISTYPED_THREAD = (
    "channel data's key \"thread_id\" is its member's, which takes a text or null, not a number"
)


def _with_a_numbered_thread(event: RoomEvent) -> RoomEvent:
    """A copy of *event* whose thread id an assignment set past its model's check."""
    changed = event.model_copy(deep=True, update={"id": uuid4().hex})
    changed.channel_data.thread_id = 5  # type: ignore[assignment]
    return changed


# What a store refuses for channel data an assignment set to a dict (RFC §5.4).
_CHANNEL_DATA_AS_A_DICT = "an event's channel_data takes a ChannelData, not a value of type dict"


def _with_channel_data_as_a_dict(event: RoomEvent) -> RoomEvent:
    """A copy of *event* whose channel data an assignment set to a dict,
    its members well typed, past its model's check."""
    changed = event.model_copy(deep=True, update={"id": uuid4().hex})
    changed.channel_data = {"thread_id": "t1"}  # type: ignore[assignment]
    return changed


_MISTYPED_BODY = (
    "an event's member content.body is refused: Input should be a valid string, not an object"
)


def _with_a_mistyped_body(event: RoomEvent) -> RoomEvent:
    """A copy of *event* whose text an assignment set past its model's check
    to an object holding a secret (RMK-2530)."""
    changed = event.model_copy(deep=True, update={"id": uuid4().hex})
    changed.content.body = {"token": "s3cr3t"}  # type: ignore[union-attr]
    return changed


_CONTENT_AS_A_DICT = "an event's content takes a content, not a value of type dict"


def _with_content_as_a_dict(event: RoomEvent) -> RoomEvent:
    """A copy of *event* whose content an assignment set past its model's
    check to a dict, which a strict read of the event would take for a
    content (RMK-2530)."""
    changed = event.model_copy(deep=True, update={"id": uuid4().hex})
    changed.content = {"type": "text", "body": "s3cr3t"}  # type: ignore[assignment]
    return changed


_ARGUMENTS_AS_A_TEXT = "an event's member content.arguments takes an object, not a text"


def _with_arguments_as_a_text(event: RoomEvent) -> RoomEvent:
    """A copy of *event* whose content is a tool call whose arguments, a
    member that takes any object, an assignment set past its model's check
    to a text (RMK-2530)."""
    changed = event.model_copy(deep=True, update={"id": uuid4().hex})
    call = ToolCallContent(tool_name="t", tool_id="c1")
    call.arguments = "s3cr3t"  # type: ignore[assignment]
    changed.content = call
    return changed


_RAW_PAYLOAD_AS_A_TEXT = "an event source's raw_payload takes an object, not a text"


def _with_raw_payload_as_a_text(event: RoomEvent) -> RoomEvent:
    """A copy of *event* whose source's raw payload an assignment set past
    its model's check to a text (RMK-2530)."""
    changed = event.model_copy(deep=True, update={"id": uuid4().hex})
    changed.source.raw_payload = "s3cr3t"  # type: ignore[assignment]
    return changed


async def _modify_with_mistyped_member(event: RoomEvent, ctx: RoomContext) -> HookResult:
    return HookResult.modify(_with_a_numbered_thread(event))


def _engine(fn: object, *, fail_closed: bool) -> HookEngine:
    engine = HookEngine()
    engine.register(
        HookRegistration(
            trigger=HookTrigger.BEFORE_BROADCAST,
            execution=HookExecution.SYNC,
            fn=fn,  # type: ignore[arg-type]
            name="pii",
            timeout=0.05,
            fail_closed=fail_closed,
        )
    )
    return engine


class TestEngine:
    @pytest.mark.parametrize(
        ("fn", "reason"),
        [
            (_slow, "hook_timeout:pii"),
            (_raises, "hook_error:pii"),
            (_not_a_result, "hook_invalid_result:pii"),
            (_modify_with_string, "hook_invalid_result:pii"),
            (_modify_with_mistyped_member, "hook_error:pii"),
        ],
    )
    async def test_fail_closed_hook_blocks_with_named_reason(
        self, fn: object, reason: str
    ) -> None:
        engine = _engine(fn, fail_closed=True)
        result = await engine.run_sync_hooks(
            "r1", HookTrigger.BEFORE_BROADCAST, make_event(), _ctx()
        )
        assert result.allowed is False
        assert result.reason == reason
        assert result.blocked_by == "pii"

    @pytest.mark.parametrize("fn", [_slow, _raises, _not_a_result, _modify_with_mistyped_member])
    async def test_default_hook_stays_fail_open(self, fn: object) -> None:
        engine = _engine(fn, fail_closed=False)
        result = await engine.run_sync_hooks(
            "r1", HookTrigger.BEFORE_BROADCAST, make_event(), _ctx()
        )
        assert result.allowed is True
        assert result.hook_errors

    async def test_fail_closed_trigger_keeps_its_reason(self) -> None:
        engine = HookEngine()
        engine.register(
            HookRegistration(
                trigger=HookTrigger.BEFORE_TTS,
                execution=HookExecution.SYNC,
                fn=_raises,
                name="tts",
            )
        )
        result = await engine.run_sync_hooks(
            "r1", HookTrigger.BEFORE_TTS, "hello", _ctx(), skip_event_filter=True
        )
        assert result.allowed is False
        assert result.reason == "hook tts failed: scanner down"
        assert result.blocked_by is None


async def _wrong_payload_with_effects(event: RoomEvent, ctx: RoomContext) -> HookResult:
    return HookResult(
        action="modify",
        event="not an event",
        tasks=[Task(id="t1", room_id="r1", title="Review")],
        observations=[Observation(id="o1", room_id="r1", channel_id="sms1", content="Scan")],
        injected_events=[InjectedEvent(event=event, target_channel_ids=["ws1"])],
    )


class TestInbound:
    @pytest.mark.parametrize("fail_closed", [False, True])
    async def test_a_wrong_payload_keeps_effects_but_never_reaches_the_room(
        self, fail_closed: bool
    ) -> None:
        """RFC §9.3: Python permits a wrong payload type; Rust's callback is typed."""
        kit = RoomKit()
        sender, peer = SimpleChannel("sms1"), SimpleChannel("ws1")
        for channel in (sender, peer):
            kit.register_channel(channel)
        await kit.create_room(room_id="r1")
        for channel in (sender, peer):
            await kit.attach_channel("r1", channel.channel_id)
        seen: list[RoomEvent] = []

        async def later(event: RoomEvent, ctx: RoomContext) -> HookResult:
            seen.append(event)
            return HookResult.allow()

        kit.hook(HookTrigger.BEFORE_BROADCAST, name="wrong", fail_closed=fail_closed)(
            _wrong_payload_with_effects
        )
        kit.hook(HookTrigger.BEFORE_BROADCAST, name="later", priority=1)(later)
        try:
            result = await kit.process_inbound(
                InboundMessage(channel_id="sms1", sender_id="u1", content=TextContent(body="hi")),
                room_id="r1",
            )
            assert result.blocked is fail_closed
            assert result.reason == ("hook_invalid_result:wrong" if fail_closed else None)
            assert [event.content for event in seen] == (
                [] if fail_closed else [TextContent(body="hi")]
            )
            assert len(peer.delivered) == (0 if fail_closed else 1)
            assert [task.id for task in await kit.store.list_tasks("r1")] == ["t1"]
            assert [item.id for item in await kit.store.list_observations("r1")] == ["o1"]
            events = await kit.store.list_events(
                "r1", event_filter=EventFilter(include_blocked=True)
            )
            messages = [event for event in events if isinstance(event.content, TextContent)]
            assert len(messages) == 1
            assert messages[0].content == TextContent(body="hi")
            assert messages[0].blocked_by == ("wrong" if fail_closed else None)
        finally:
            await kit.close()

    @pytest.mark.parametrize(
        ("held", "change", "refusal"),
        [
            ("modify", _with_a_numbered_thread, _MISTYPED_THREAD),
            ("injection", _with_a_numbered_thread, _MISTYPED_THREAD),
            ("modify", _with_channel_data_as_a_dict, _CHANNEL_DATA_AS_A_DICT),
            ("modify", _with_a_mistyped_body, _MISTYPED_BODY),
            ("injection", _with_a_mistyped_body, _MISTYPED_BODY),
            ("modify", _with_content_as_a_dict, _CONTENT_AS_A_DICT),
            ("injection", _with_content_as_a_dict, _CONTENT_AS_A_DICT),
            ("modify", _with_arguments_as_a_text, _ARGUMENTS_AS_A_TEXT),
            ("injection", _with_arguments_as_a_text, _ARGUMENTS_AS_A_TEXT),
            ("modify", _with_raw_payload_as_a_text, _RAW_PAYLOAD_AS_A_TEXT),
            ("injection", _with_raw_payload_as_a_text, _RAW_PAYLOAD_AS_A_TEXT),
        ],
        ids=[
            "modify",
            "injection",
            "channel data as a dict",
            "body modify",
            "body injection",
            "content as a dict modify",
            "content as a dict injection",
            "arguments as a text modify",
            "arguments as a text injection",
            "raw payload as a text modify",
            "raw payload as a text injection",
        ],
    )
    async def test_a_result_holding_a_mistyped_member_is_the_hook_s_failure(
        self, held: str, change: Callable[[RoomEvent], RoomEvent], refusal: str
    ) -> None:
        """RFC §5.4, §9.3: a member an assignment set to a type it does not
        take, in a hook's replacement or in an event it injects, fails the
        hook as its model would have failed it when built: a ``hook_error``
        naming the member, never the value, nothing of the result applied,
        and the event goes out and is stored as it was (fail-open). Channel
        data that is no ChannelData fails it alike."""
        kit = RoomKit()
        sender, peer = SimpleChannel("sms1"), SimpleChannel("ws1")
        for channel in (sender, peer):
            kit.register_channel(channel)
        await kit.create_room(room_id="r1")
        for channel in (sender, peer):
            await kit.attach_channel("r1", channel.channel_id)
        errors: list[FrameworkEvent] = []

        @kit.on("hook_error")
        async def failed(event: FrameworkEvent) -> None:
            errors.append(event)

        async def tag(event: RoomEvent, ctx: RoomContext) -> HookResult:
            changed = change(event)
            if held == "modify":
                return HookResult.modify(changed)
            return HookResult.allow([InjectedEvent(event=changed, target_channel_ids=["ws1"])])

        kit.hook(HookTrigger.BEFORE_BROADCAST, name="tag")(tag)
        try:
            result = await kit.process_inbound(
                InboundMessage(channel_id="sms1", sender_id="u1", content=TextContent(body="hi")),
                room_id="r1",
            )

            assert result.blocked is False
            assert [error.data for error in errors] == [{"hook": "tag", "error": refusal}]
            assert [event.channel_data.thread_id for event in peer.delivered] == [None]
            events = await kit.store.list_events("r1")
            messages = [event for event in events if isinstance(event.content, TextContent)]
            assert [event.channel_data.thread_id for event in messages] == [None]
        finally:
            await kit.close()

    async def test_a_payload_changed_in_place_is_refused_by_the_store(self) -> None:
        """RFC §5.4, HITL 1771591f: a hook that sets a member of the event it
        was handed to a type the member does not take, and allows, fails
        nothing at the hook: the store's write refuses the event, and
        ``process_inbound`` raises that ``ValueError``. Nothing is stored or
        delivered, no index is taken, and the room's next message goes in."""
        kit = RoomKit()
        sender, peer = SimpleChannel("sms1"), SimpleChannel("ws1")
        for channel in (sender, peer):
            kit.register_channel(channel)
        await kit.create_room(room_id="r1")
        for channel in (sender, peer):
            await kit.attach_channel("r1", channel.channel_id)
        errors: list[FrameworkEvent] = []

        @kit.on("hook_error")
        async def failed(event: FrameworkEvent) -> None:
            errors.append(event)

        async def tag(event: RoomEvent, ctx: RoomContext) -> HookResult:
            if event.content == TextContent(body="hi"):
                event.channel_data.thread_id = 5  # type: ignore[assignment]
            return HookResult.allow()

        kit.hook(HookTrigger.BEFORE_BROADCAST, name="tag")(tag)
        try:
            before = await kit.store.list_events("r1")
            with pytest.raises(ValueError) as raised:
                await kit.process_inbound(
                    InboundMessage(
                        channel_id="sms1", sender_id="u1", content=TextContent(body="hi")
                    ),
                    room_id="r1",
                )

            assert str(raised.value) == _MISTYPED_THREAD
            assert errors == []
            assert peer.delivered == []
            assert await kit.store.list_events("r1") == before
            result = await kit.process_inbound(
                InboundMessage(
                    channel_id="sms1", sender_id="u1", content=TextContent(body="again")
                ),
                room_id="r1",
            )
            assert result.blocked is False
            after = await kit.store.list_events("r1")
            assert [event.index for event in after] == list(range(len(before) + 1))
            assert after[-1].content == TextContent(body="again")
        finally:
            await kit.close()

    async def test_timed_out_check_blocks_the_message(self) -> None:
        kit = RoomKit()
        sender, peer = SimpleChannel("sms1"), SimpleChannel("ws1")
        kit.register_channel(sender)
        kit.register_channel(peer)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "sms1")
        await kit.attach_channel("r1", "ws1")

        kit.hook(
            HookTrigger.BEFORE_BROADCAST, name="pii_detection", timeout=0.05, fail_closed=True
        )(_slow)

        result = await kit.process_inbound(
            InboundMessage(channel_id="sms1", sender_id="u1", content=TextContent(body="hi")),
            room_id="r1",
        )

        assert result.blocked is True
        assert result.reason == "hook_timeout:pii_detection"
        assert result.event is not None
        assert result.event.status == EventStatus.BLOCKED
        assert result.event.blocked_by == "pii_detection"
        assert peer.delivered == []

    async def test_room_hook_accepts_fail_closed(self) -> None:
        kit = RoomKit()
        kit.register_channel(SimpleChannel("sms1"))
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "sms1")
        await kit.add_room_hook(
            "r1",
            HookTrigger.BEFORE_BROADCAST,
            HookExecution.SYNC,
            _raises,
            name="pii",
            fail_closed=True,
        )

        result = await kit.send_event("r1", "sms1", TextContent(body="hi"))

        assert result.status == EventStatus.BLOCKED
        assert result.blocked_by == "pii"
