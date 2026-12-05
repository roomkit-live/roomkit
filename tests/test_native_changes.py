"""A channel that changes a platform's message by the platform's id (RFC
§5.13, §6.6): its deliveries keep the ids, a success included, and an edit or
a delete reaches it natively with them, or as its text form when the change
cannot be made there."""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

import pytest

from roomkit import RoomKit, TransportChannel
from roomkit._media import text_form
from roomkit.channels._mark_copies import compile_mark_patterns
from roomkit.channels.ai import AIChannel
from roomkit.channels.base import Channel
from roomkit.models.channel import ChannelBinding, ChannelCapabilities, ChannelOutput
from roomkit.models.context import RoomContext
from roomkit.models.delivery import InboundMessage, ProviderResult
from roomkit.models.enums import (
    ChannelCategory,
    ChannelType,
    DeleteType,
    EditSource,
    EventType,
    HookTrigger,
)
from roomkit.models.event import (
    DeleteContent,
    EditContent,
    EventContent,
    EventSource,
    MediaContent,
    RoomEvent,
    TextContent,
)
from roomkit.models.hook import HookResult, InjectedEvent
from roomkit.providers.ai.mock import MockAIProvider
from roomkit.providers.http_errors import fully_sent, partly_sent
from roomkit.store.base import ConversationStore
from roomkit.store.memory import InMemoryStore
from tests.test_framework import SimpleChannel

_BY_ID = ChannelCapabilities(
    supports_edit=True, supports_delete=True, changes_by_provider_message_id=True
)
_BY_EVENT_ID = ChannelCapabilities(supports_edit=True, supports_delete=True)


def _sent(*ids: str) -> ProviderResult:
    return fully_sent([ProviderResult(success=True, provider_message_id=i) for i in ids])


class Platform:
    """A provider that answers each send with the next of its results,
    the last one again once they run out, or with none given a message of
    its own id each, ``m1`` first, and keeps what it was handed."""

    def __init__(self, *results: ProviderResult) -> None:
        self.results = list(results)
        self.sent: list[EventContent] = []
        self.entered = asyncio.Event()
        self.release: asyncio.Event | None = None

    async def send(self, event: RoomEvent, *, to: str) -> ProviderResult:
        self.sent.append(event.content)
        self.entered.set()
        if self.release is not None:
            await self.release.wait()
        if not self.results:
            return _sent(f"m{len(self.sent)}")
        return self.results[min(len(self.sent), len(self.results)) - 1]

    async def close(self) -> None:
        pass


async def _room(*transports: tuple[str, Platform, ChannelCapabilities]) -> RoomKit:
    kit = RoomKit()
    kit.register_channel(SimpleChannel("in"))
    for channel_id, platform, capabilities in transports:
        kit.register_channel(
            TransportChannel(
                channel_id, ChannelType.SMS, provider=platform, capabilities=capabilities
            )
        )
    await kit.create_room(room_id="r1")
    await kit.attach_channel("r1", "in")
    for channel_id, _, _ in transports:
        await kit.attach_channel("r1", channel_id, metadata={"phone_number": "+15550000009"})
    return kit


async def _say(kit: RoomKit, content: EventContent) -> RoomEvent:
    event_type = {EditContent: EventType.EDIT, DeleteContent: EventType.DELETE}.get(
        type(content), EventType.MESSAGE
    )
    return await kit.send_event("r1", "in", content, event_type=event_type, participant_id="u1")


def _edit(target: RoomEvent, new: EventContent | None = None) -> EditContent:
    return EditContent(target_event_id=target.id, new_content=new or TextContent(body="Hi"))


def _forged(change: EditContent) -> EditContent:
    """*change* arriving with platform ids of its own, which only the
    framework sets (RFC §6.6)."""
    return change.model_copy(update={"target_provider_message_ids": ["forged"]})


def _delete(target: RoomEvent) -> DeleteContent:
    return DeleteContent(target_event_id=target.id, delete_type=DeleteType.SENDER)


@pytest.fixture
async def marks_compiled() -> None:
    """The patterns of the marks an agent compiles as it is attached (RFC
    §6.4), compiled before the test: once a process, they take over a
    second, which is no part of what the test checks."""
    await compile_mark_patterns()


class TestTheIdsAreKept:
    async def test_a_success_keeps_the_ids_of_a_channel_that_changes_by_them(self) -> None:
        """Only its: a channel that changes by the event's id, or none,
        still records nothing of a clean set."""
        by_id, other = Platform(_sent("m1", "m2")), Platform(_sent("x1"))
        kit = await _room(("tg", by_id, _BY_ID), ("ws", other, _BY_EVENT_ID))

        sent = await _say(kit, TextContent(body="Hello"))
        stored = await kit.store.get_event(sent.id)
        await kit.close()

        assert set(stored.delivery_results) == {"tg"}
        recorded = stored.delivery_results["tg"]
        assert recorded["status"] == "sent"
        assert recorded["provider_message_id"] == "m1"
        assert recorded["provider_result"]["metadata"]["sent_message_ids"] == ["m1", "m2"]

    async def test_an_agent_s_response_keeps_them_too(self, marks_compiled: None) -> None:
        """A response's set records no failure (RFC §5.13), and still keeps
        the ids a later change of the response needs."""
        platform = Platform(_sent("m1"))
        kit = await _room(("tg", platform, _BY_ID))
        kit.register_channel(AIChannel("ai", provider=MockAIProvider(responses=["Hi there"])))
        await kit.attach_channel("r1", "ai")

        await kit.process_inbound(
            InboundMessage(channel_id="in", sender_id="u1", content=TextContent(body="Hello"))
        )
        events = await kit.store.list_events("r1")
        await kit.close()

        [response] = [e for e in events if e.source.channel_id == "ai"]
        assert response.delivery_results["tg"]["provider_message_id"] == "m1"

    async def test_a_change_right_after_its_target_reads_the_target_s_ids(self) -> None:
        """The change is committed while its target is still being sent: its
        delivery, behind the target's in the room, reads the ids the target's
        delivery left."""
        platform = Platform(_sent("m1"))
        platform.release = asyncio.Event()
        kit = await _room(("tg", platform, _BY_ID))

        sending = asyncio.create_task(_say(kit, TextContent(body="Hello")))
        await asyncio.wait_for(platform.entered.wait(), 1)
        [target] = [
            e for e in await kit.store.list_events("r1") if e.content == TextContent(body="Hello")
        ]
        editing = asyncio.create_task(_say(kit, _edit(target)))
        await asyncio.sleep(0)
        platform.release.set()
        await asyncio.wait_for(asyncio.gather(sending, editing), 1)
        await kit.close()

        edited = platform.sent[1]
        assert isinstance(edited, EditContent)
        assert edited.target_provider_message_ids == ["m1"]
        assert edited.new_content == TextContent(body="Hi")


_REFUSED = ProviderResult(success=False, error="rejected", metadata={"retryable": False})
_PARTLY = partly_sent(_REFUSED, [ProviderResult(success=True, provider_message_id="m1")])


@pytest.mark.parametrize(
    ("first", "change", "native_ids"),
    [
        (_sent("m1"), "edit", ["m1"]),
        (_sent("m1"), "delete", ["m1"]),
        (_sent("m1", "m2"), "delete", ["m1", "m2"]),
        (_PARTLY, "delete", ["m1"]),
        (_sent("m1", "m2"), "edit", None),
        (_PARTLY, "edit", None),
        (_sent("m1"), "edit-to-a-file", None),
        (ProviderResult(success=True), "edit", None),
        (ProviderResult(success=True), "delete", None),
        (_REFUSED, "delete", None),
    ],
    ids=[
        "edit-of-one-message",
        "delete-of-one-message",
        "delete-of-a-split-message",
        "delete-of-a-partly-sent-message",
        "edit-of-a-split-message",
        "edit-of-a-partly-sent-message",
        "edit-to-a-file",
        "edit-of-a-message-sent-without-an-id",
        "delete-of-a-message-sent-without-an-id",
        "delete-of-a-message-never-sent",
    ],
)
async def test_a_change_is_native_only_with_the_ids_it_needs(
    first: ProviderResult, change: str, native_ids: list[str] | None
) -> None:
    """RFC §6.6: an edit is native for a text sent as one message, edited to
    a text; a delete for every message the send left on the platform. Any
    other change reaches the channel as its text form, a new message."""
    platform = Platform(first, _sent("m9"))
    kit = await _room(("tg", platform, _BY_ID))
    target = await _say(kit, TextContent(body="Hello"))
    new = MediaContent(url="https://example.com/a.jpg", mime_type="image/jpeg")
    content = {
        "edit": _edit(target),
        "edit-to-a-file": _edit(target, new),
        "delete": _delete(target),
    }[change]

    change = await _say(kit, content)
    stored = await kit.store.get_event(change.id)
    await kit.close()

    # A change's own set keeps no ids: no change targets a change.
    assert stored is not None and stored.delivery_results == {}
    delivered = platform.sent[-1]
    if native_ids is None:
        assert delivered == TextContent(body=text_form(content))
    else:
        assert type(delivered) is type(content)
        assert delivered.model_dump() == {
            **content.model_dump(),
            "target_provider_message_ids": native_ids,
        }


async def test_a_message_from_before_the_ids_were_kept_takes_the_text_form() -> None:
    """A message whose delivery kept no id (sent before the channel changed
    by the platform's id, or by another channel) is changed as its text form,
    on each channel that needs the ids, while a channel that changes by the
    event's id is still handed the change as is."""
    by_id, other = Platform(_sent("m1")), Platform(_sent("x1"))
    kit = await _room(("tg", by_id, _BY_ID), ("ws", other, _BY_EVENT_ID))
    target = await _say(kit, TextContent(body="Hello"))
    await kit.store.record_delivery_results("r1", target.id, {})

    await _say(kit, _edit(target))
    await kit.close()

    assert by_id.sent[-1] == TextContent(body="Correction: Hi")
    assert other.sent[-1] == _edit(target)


@pytest.mark.parametrize("change", ["edit", "delete"])
async def test_a_channel_that_does_not_declare_the_change_takes_its_text_form(
    change: str,
) -> None:
    """The ids are kept, and a change the channel does not declare is still
    its text form."""
    platform = Platform(_sent("m1"))
    capabilities = _BY_ID.model_copy(update={f"supports_{change}": False})
    kit = await _room(("tg", platform, capabilities))
    target = await _say(kit, TextContent(body="Hello"))

    await _say(kit, _edit(target) if change == "edit" else _delete(target))
    await kit.close()

    text = "Correction: Hi" if change == "edit" else "[Message deleted]"
    assert platform.sent[-1] == TextContent(body=text)


class _Agent(Channel):
    """An agent that answers ``hi`` with a draft and ``fix it`` with an edit
    of its draft."""

    channel_type = ChannelType.AI
    category = ChannelCategory.INTELLIGENCE

    def __init__(self, channel_id: str, store: ConversationStore) -> None:
        super().__init__(channel_id)
        self.store = store

    async def handle_inbound(self, message: InboundMessage, context: RoomContext) -> RoomEvent:
        raise NotImplementedError

    async def on_event(
        self, event: RoomEvent, binding: ChannelBinding, context: RoomContext
    ) -> ChannelOutput:
        source = EventSource(channel_id=self.channel_id, channel_type=ChannelType.AI)
        said = event.content.body if isinstance(event.content, TextContent) else None
        if said == "hi":
            draft = RoomEvent(room_id="r1", source=source, content=TextContent(body="draft"))
            return ChannelOutput(responded=True, response_events=[draft])
        if said == "fix it":
            [draft] = [
                e
                for e in await self.store.list_events("r1")
                if e.source.channel_id == self.channel_id
            ]
            content = _forged(_edit(draft))
            edit = RoomEvent(room_id="r1", type=EventType.EDIT, source=source, content=content)
            return ChannelOutput(responded=True, response_events=[edit])
        return ChannelOutput.empty()

    async def deliver(
        self, event: RoomEvent, binding: ChannelBinding, context: RoomContext
    ) -> ChannelOutput:
        return ChannelOutput.empty()


async def _an_agent_edits_its_draft(kit: RoomKit) -> None:
    kit.register_channel(_Agent("agent", kit.store))
    await kit.attach_channel("r1", "agent", category=ChannelCategory.INTELLIGENCE)
    await _say(kit, TextContent(body="hi"))
    await _say(kit, TextContent(body="fix it"))


async def _a_hook_edits_a_message(kit: RoomKit) -> None:
    target = await _say(kit, TextContent(body="Hello"))

    @kit.hook(HookTrigger.BEFORE_BROADCAST)
    async def moderate(event: RoomEvent, ctx: RoomContext) -> HookResult:
        if event.content != TextContent(body="go"):
            return HookResult.allow()
        source = EventSource(channel_id="moderator", channel_type=ChannelType.SYSTEM)
        edit = _forged(_edit(target)).model_copy(update={"edit_source": EditSource.SYSTEM})
        change = RoomEvent(room_id="r1", type=EventType.EDIT, source=source, content=edit)
        return HookResult.allow([InjectedEvent(event=change, target_channel_ids=["tg"])])

    await _say(kit, TextContent(body="go"))


async def _a_sender_edits_a_message(kit: RoomKit) -> None:
    await _say(kit, _forged(_edit(await _say(kit, TextContent(body="Hello")))))


@pytest.mark.parametrize(
    ("make", "ids"),
    [
        (_a_sender_edits_a_message, ["m1"]),
        (_an_agent_edits_its_draft, ["m2"]),
        (_a_hook_edits_a_message, ["m1"]),
    ],
    ids=["a-message", "an-agent-s-response", "a-hook-s-injected-event"],
)
async def test_an_edit_is_native_whichever_pass_commits_it(make, ids: list[str]) -> None:
    """A sender's edit, an agent's of its own answer and a hook's each read
    the target as their commit found it (RFC §10.3). Each arrives naming a
    forged id: it is stored without it, and the channel is handed the ids
    its delivery kept (RFC §6.6)."""
    platform = Platform()
    kit = await _room(("tg", platform, _BY_ID))

    await make(kit)
    stored = [e.content for e in await kit.store.list_events("r1") if e.type == EventType.EDIT]
    await kit.close()

    [edit] = [c for c in platform.sent if isinstance(c, EditContent)]
    assert edit.target_provider_message_ids == ids
    assert [c.target_provider_message_ids for c in stored] == [None]


class _NaiveStore(InMemoryStore):
    """A third-party store on the default ``record_delivery_results``: its
    ``update_event`` writes the row as given, the one store the default
    serves. Once the edit is committed, it lets the record's write go on,
    so that the record has read the message before the edit and writes it
    after."""

    record_delivery_results = ConversationStore.record_delivery_results
    records_delivery_results_alone = False

    def __init__(self) -> None:
        super().__init__()
        self.recording = asyncio.Event()
        self.edit_committed = asyncio.Event()

    async def commit_event(self, room_id: str, event: RoomEvent, **kwargs: Any) -> RoomEvent:
        committed = await super().commit_event(room_id, event, **kwargs)
        if event.type == EventType.EDIT:
            self.edit_committed.set()
        return committed

    async def update_event(self, event: RoomEvent) -> RoomEvent:
        if event.delivery_results and not self.edit_committed.is_set():
            # The record's write, once its read: the edit may commit now.
            self.recording.set()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.edit_committed.wait(), 0.05)
        self._events[event.id] = event
        return event


class _RewritingStore(_NaiveStore):
    """A store with a record of its own that reads the event and writes it
    back whole, as the default does, and does not say it writes the map
    alone."""

    async def record_delivery_results(
        self, room_id: str, event_id: str, results: dict[str, Any]
    ) -> None:
        stored = await self.get_event(event_id)
        if stored is not None and stored.room_id == room_id:
            await self.update_event(stored.model_copy(update={"delivery_results": results}))


@pytest.mark.parametrize(
    "store_class", [_NaiveStore, _RewritingStore], ids=["default-record", "own-record"]
)
async def test_a_store_whose_record_rewrites_the_event_loses_no_edit_meanwhile(
    store_class: type[_NaiveStore],
) -> None:
    """RFC §5.13: a store whose record does not write the map alone
    (``records_delivery_results_alone`` false), the default's or its own,
    reads the event and writes it back whole. Its record of the ids is
    written under the room lock, once the set has left the lane: an edit
    committed meanwhile is never written over. Written under the claim, it
    was (RMK-2456 review)."""
    store = store_class()
    platform = Platform()
    kit = RoomKit(store=store)
    kit.register_channel(SimpleChannel("in"))
    kit.register_channel(
        TransportChannel("tg", ChannelType.SMS, provider=platform, capabilities=_BY_ID)
    )
    await kit.create_room(room_id="r1")
    await kit.attach_channel("r1", "in")
    await kit.attach_channel("r1", "tg", metadata={"phone_number": "+15550000009"})

    hello = asyncio.create_task(_say(kit, TextContent(body="Hello")))
    await store.recording.wait()
    [target] = [e for e in await store.list_events("r1") if e.type == EventType.MESSAGE]
    await _say(kit, _edit(target))
    await hello
    stored = await kit.store.get_event(target.id)
    await kit.close()

    assert stored is not None and stored.content == TextContent(body="Hi")
