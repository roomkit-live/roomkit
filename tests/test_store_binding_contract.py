"""Binding serialization contract shared by all conversation stores, and the
timeline rules every store keeps alike."""

from __future__ import annotations

import math
import os
import re
import sqlite3
import time
import traceback
import warnings
from collections.abc import AsyncIterator, Iterator
from dataclasses import InitVar, dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum, IntEnum, StrEnum
from typing import Any
from uuid import UUID, uuid4

import pytest
from pydantic import BaseModel

from roomkit import InboundMessage, RoomKit
from roomkit.channels import SMSChannel
from roomkit.channels.addressing import written_recipient
from roomkit.core.exceptions import (
    EventIndexTakenError,
    EventNotFoundError,
    IdempotencyKeyTakenError,
)
from roomkit.core.inbound_router import DefaultInboundRoomRouter
from roomkit.models.channel import (
    ChannelBinding,
    ChannelCapabilities,
    RateLimit,
    RetryPolicy,
)
from roomkit.models.delivery import DeliveryOutcome, InboundResult
from roomkit.models.enums import (
    ChannelType,
    EventDirection,
    EventStatus,
    EventType,
    ParticipantStatus,
    RoomStatus,
)
from roomkit.models.event import (
    ChannelData,
    CompositeContent,
    DeleteContent,
    EditContent,
    RichContent,
    RoomEvent,
    SystemContent,
    TextContent,
    ToolCallContent,
)
from roomkit.models.identity import Identity
from roomkit.models.participant import Participant
from roomkit.models.room import Room
from roomkit.models.store_filter import EventFilter, RoomFilter
from roomkit.models.task import Observation, Task
from roomkit.models.verification import Verification, VerificationRequest
from roomkit.models.voice_delivery import VoiceDeliveryRecord
from roomkit.providers.sms.mock import MockSMSProvider
from roomkit.store.base import ConversationStore
from roomkit.store.memory import InMemoryStore
from roomkit.store.sqlite import SQLiteStore
from tests.conftest import make_event
from tests.store_refusals import (
    LONE,
    quotes_the_value,
    record_of,
    refused_reads,
    refused_writes,
    seed,
    unkept_writes,
    written_records,
)


@pytest.fixture(params=["memory", "sqlite", "postgres"])
async def contract_store(request: pytest.FixtureRequest) -> AsyncIterator[ConversationStore]:
    store: ConversationStore
    if request.param == "memory":
        store = InMemoryStore()
    elif request.param == "sqlite":
        store = SQLiteStore(":memory:")
    else:
        dsn = os.environ.get("POSTGRES_DSN")
        if not dsn:
            pytest.skip("POSTGRES_DSN not set")
        from roomkit.store.postgres import PostgresStore

        store = PostgresStore(dsn=dsn)
        await store.init(min_size=1, max_size=2)
    try:
        yield store
    finally:
        await store.close()


async def test_binding_round_trip_and_policy_updates(contract_store: ConversationStore) -> None:
    room = await contract_store.create_room(Room(id=uuid4().hex))
    binding = ChannelBinding(
        room_id=room.id,
        channel_id="sms",
        channel_type="sms",
        access="read_only",
        muted=True,
        output_muted=True,
        visibility="private",
        participant_id="alice",
        group=True,
        last_read_index=4,
        metadata={"nested": {"key": [1]}},
        rate_limit=RateLimit(max_per_minute=30),
        retry_policy=RetryPolicy(max_retries=7, base_delay_seconds=0.3),
    )
    try:
        await contract_store.add_binding(binding)
        assert await contract_store.get_binding(room.id, "sms") == binding
        assert await contract_store.list_bindings(room.id) == [binding]
        changed = binding.model_copy(update={"rate_limit": RateLimit(max_per_second=2)})
        await contract_store.add_binding(changed)
        assert await contract_store.get_binding(room.id, "sms") == changed
        changed = changed.model_copy(update={"retry_policy": RetryPolicy(max_retries=2)})
        await contract_store.update_binding(changed)
        assert await contract_store.get_binding(room.id, "sms") == changed
        cleared = changed.model_copy(update={"rate_limit": None, "retry_policy": None})
        await contract_store.update_binding(cleared)
        assert await contract_store.get_binding(room.id, "sms") == cleared
    finally:
        await contract_store.delete_room(room.id)


async def test_binding_order_survives_updates_and_reattach(
    contract_store: ConversationStore,
) -> None:
    """The first streaming target is the first attached, even at the same timestamp."""
    room = await contract_store.create_room(Room(id=uuid4().hex))
    at = datetime(2026, 1, 1, tzinfo=UTC)
    first = ChannelBinding(
        room_id=room.id, channel_id="z", channel_type=ChannelType.SMS, attached_at=at
    )
    second = first.model_copy(update={"channel_id": "a"})
    try:
        await contract_store.add_binding(first)
        await contract_store.add_binding(second)
        for operation in ("initial", "update", "upsert", "reattach"):
            changed = first.model_copy(update={"muted": True})
            if operation == "update":
                await contract_store.update_binding(changed)
            elif operation == "upsert":
                await contract_store.add_binding(changed)
            elif operation == "reattach":
                assert await contract_store.remove_binding(room.id, "z")
                await contract_store.add_binding(first)
            expected = ["a", "z"] if operation == "reattach" else ["z", "a"]
            bindings = await contract_store.list_bindings(room.id)
            assert [b.channel_id for b in bindings] == expected, operation
            _, contextual, _ = await contract_store.load_room_context(room.id)
            assert [b.channel_id for b in contextual] == expected, operation
    finally:
        await contract_store.delete_room(room.id)


async def test_binding_exists_answers_as_get_binding_does(
    contract_store: ConversationStore,
) -> None:
    """Routing's yes/no (RFC §10.1 step 2) is the one ``get_binding`` would give."""
    room = await contract_store.create_room(Room(id=uuid4().hex))
    try:
        assert not await contract_store.binding_exists(room.id, "sms")
        await contract_store.add_binding(
            ChannelBinding(room_id=room.id, channel_id="sms", channel_type=ChannelType.SMS)
        )
        assert await contract_store.binding_exists(room.id, "sms")
        assert not await contract_store.binding_exists(room.id, "email")
        assert not await contract_store.binding_exists(uuid4().hex, "sms")
        await contract_store.remove_binding(room.id, "sms")
        assert not await contract_store.binding_exists(room.id, "sms")
    finally:
        await contract_store.delete_room(room.id)


@pytest.mark.parametrize("newest_first", [False, True])
@pytest.mark.parametrize("cursor", ["after", "before", "offset"])
async def test_pagination_order_contract(
    contract_store: ConversationStore, newest_first: bool, cursor: str
) -> None:
    """A cursor or ``newest_first`` selects the *window*; the page is always
    rendered ascending (RFC §14.1). ``before_index`` and the newest-first
    offset page both come back oldest-first, so ``page[-1]`` is the newest
    event of the window on every backend, never ``page[0]``. The ``offset=99``
    under a cursor asserts the other half of the rule: a cursor ignores
    ``offset``."""
    room = await contract_store.create_room(Room(id=uuid4().hex))
    try:
        for i in range(6):
            await contract_store.add_event(make_event(room_id=room.id, index=i, body=str(i)))
        if cursor == "after":
            page = await contract_store.list_events(
                room.id, after_index=1, newest_first=newest_first, limit=2, offset=99
            )
            expected = [2, 3]
        elif cursor == "before":
            page = await contract_store.list_events(
                room.id, before_index=4, newest_first=newest_first, limit=2, offset=99
            )
            expected = [2, 3]
        else:
            page = await contract_store.list_events(
                room.id, newest_first=newest_first, limit=2, offset=1
            )
            expected = [3, 4] if newest_first else [1, 2]
        assert [event.index for event in page] == expected
    finally:
        await contract_store.delete_room(room.id)


@pytest.mark.parametrize(
    "window",
    [{}, {"newest_first": True}, {"after_index": 0}, {"before_index": 4}],
    ids=["oldest", "newest", "after", "before"],
)
async def test_a_page_of_no_events_is_empty_whatever_its_window(
    contract_store: ConversationStore, window: dict[str, Any]
) -> None:
    """``limit=0`` asks for no event, below a cursor as anywhere else: the
    memory store's ``before_index`` window returned the whole window."""
    room = await contract_store.create_room(Room(id=uuid4().hex))
    try:
        for i in range(6):
            await contract_store.add_event(make_event(room_id=room.id, index=i, body=str(i)))

        assert await contract_store.list_events(room.id, limit=0, **window) == []
    finally:
        await contract_store.delete_room(room.id)


async def test_refused_rows_are_served_on_request_only(contract_store: ConversationStore) -> None:
    """RFC §14.1: a timeline read serves what the room received. A row stored
    BLOCKED is skipped by default, before the page is cut; ``include_blocked``
    lifts the filter, ``get_event`` never applies it, and ``get_conversation``
    reads the whole conversation because hooks read it whole (§7.5 rule 8)."""
    room = await contract_store.create_room(Room(id=uuid4().hex))
    try:
        root = make_event(room_id=room.id, index=0, body="0")
        refused = make_event(
            room_id=room.id,
            index=1,
            body="refused",
            status=EventStatus.BLOCKED,
            blocked_by="spam",
            parent_event_id=root.id,
        )
        reply = make_event(room_id=room.id, index=2, body="2", parent_event_id=root.id)
        for event in (root, refused, reply):
            await contract_store.add_event(event)

        assert [e.index for e in await contract_store.list_events(room.id)] == [0, 2]
        assert [e.index for e in await contract_store.get_timeline(room.id)] == [0, 2]
        # The filter runs ahead of the page cut: a page of two received rows is full.
        page = await contract_store.list_events(room.id, before_index=3, limit=2)
        assert [e.index for e in page] == [0, 2]

        everything = await contract_store.list_events(
            room.id, event_filter=EventFilter(include_blocked=True)
        )
        assert [e.index for e in everything] == [0, 1, 2]
        by_id = await contract_store.get_event(refused.id)
        assert by_id is not None and by_id.status == EventStatus.BLOCKED
        assert [e.index for e in await contract_store.get_conversation(room.id)] == [0, 1, 2]
        # The thread affordance and the thread list agree: one received reply.
        thread = await contract_store.list_events(
            room.id, event_filter=EventFilter(parent_event_id=root.id)
        )
        assert [e.index for e in thread] == [2]
        summaries = await contract_store.get_thread_summaries(room.id, [root.id])
        assert summaries[root.id].reply_count == 1
        assert summaries[root.id].last_reply_at == reply.created_at
    finally:
        await contract_store.delete_room(room.id)


async def test_a_filtered_count_is_the_page_it_stands_for(
    contract_store: ConversationStore,
) -> None:
    """RFC §14.1: without a filter the count is the timeline's size, refused
    rows included (a refused row consumed an index, §8.3); with a filter it
    counts exactly what ``list_events`` would serve under that filter, with no
    page, the received-rows default lifted by ``include_blocked``."""
    room = await contract_store.create_room(Room(id=uuid4().hex))
    t0 = datetime(2026, 9, 19, 12, 0, tzinfo=UTC)
    try:
        rows = [
            make_event(
                room_id=room.id,
                index=0,
                body="q1",
                channel_id="ws",
                channel_type=ChannelType.WEBSOCKET,
                created_at=t0,
            ),
            make_event(
                room_id=room.id,
                index=1,
                body="a1",
                channel_id="agent",
                channel_type=ChannelType.AI,
                created_at=t0 + timedelta(minutes=1),
            ),
            make_event(
                room_id=room.id,
                index=2,
                body="refused",
                channel_id="agent",
                channel_type=ChannelType.AI,
                status=EventStatus.BLOCKED,
                blocked_by="budget",
                created_at=t0 + timedelta(minutes=2),
            ),
            make_event(
                room_id=room.id,
                index=3,
                body="a2",
                channel_id="agent",
                channel_type=ChannelType.AI,
                created_at=t0 + timedelta(minutes=3),
            ),
            make_event(
                room_id=room.id,
                index=4,
                body="joined",
                type=EventType.SYSTEM,
                created_at=t0 + timedelta(minutes=4),
            ),
            make_event(
                room_id=room.id,
                index=5,
                body="psst",
                channel_id="ws",
                channel_type=ChannelType.WEBSOCKET,
                participant_id="alice",
                visibility="private",
                created_at=t0 + timedelta(minutes=5),
            ),
        ]
        for event in rows:
            await contract_store.add_event(event)
        ai_turns = EventFilter(event_types=[EventType.MESSAGE], source_channel_type=ChannelType.AI)

        assert await contract_store.get_event_count(room.id) == 6
        assert await contract_store.get_event_count(room.id, EventFilter()) == 5
        assert await contract_store.get_event_count(room.id, ai_turns) == 2
        assert (
            await contract_store.get_event_count(
                room.id,
                EventFilter(
                    event_types=[EventType.MESSAGE],
                    source_channel_type=ChannelType.AI,
                    include_blocked=True,
                ),
            )
            == 3
        )
        assert (
            await contract_store.get_event_count(
                room.id,
                EventFilter(
                    event_types=[EventType.MESSAGE],
                    source_channel_type=ChannelType.AI,
                    before_time=t0 + timedelta(minutes=3),
                ),
            )
            == 1
        )
        # The two received messages written after the first minute: "a2" and
        # the private one. The refused row sits between them and is not counted.
        assert (
            await contract_store.get_event_count(
                room.id,
                EventFilter(
                    event_types=[EventType.MESSAGE],
                    after_time=t0 + timedelta(minutes=1),
                ),
            )
            == 2
        )
        assert (
            await contract_store.get_event_count(room.id, EventFilter(participant_id="alice")) == 1
        )
        assert (
            await contract_store.get_event_count(room.id, EventFilter(visibility="private")) == 1
        )
        # The count is the page it stands for, on every criterion.
        for criteria in (
            ai_turns,
            EventFilter(participant_id="alice"),
            EventFilter(visibility="private"),
            EventFilter(after_time=t0 + timedelta(minutes=1)),
            EventFilter(include_blocked=True),
        ):
            page = await contract_store.list_events(room.id, limit=1000, event_filter=criteria)
            assert await contract_store.get_event_count(room.id, criteria) == len(page)
    finally:
        await contract_store.delete_room(room.id)


async def test_pages_are_rendered_by_index_not_by_clock_or_write_order(
    contract_store: ConversationStore,
) -> None:
    """RFC §14.1: the page is ascending by ``index`` whatever the order the rows
    were written or stamped in. ``created_at`` is stamped when an event is built
    and the index reserved at commit, so a concurrent commit or a backfill makes
    the two disagree; a backend sorting by clock or by insertion renders the
    same room differently from the others."""
    room = await contract_store.create_room(Room(id=uuid4().hex))
    try:
        stamped = datetime.now(UTC)
        # Written 1, 0, 2 with the clock running backwards along the index.
        for i in (1, 0, 2):
            await contract_store.add_event(
                make_event(
                    room_id=room.id,
                    index=i,
                    body=str(i),
                    created_at=stamped - timedelta(seconds=i),
                )
            )
        head = await contract_store.list_events(room.id)
        tail = await contract_store.list_events(room.id, limit=2, newest_first=True)
        forward = await contract_store.list_events(room.id, after_index=0)
        assert [e.index for e in head] == [0, 1, 2]
        assert [e.index for e in tail] == [1, 2]
        assert [e.index for e in forward] == [1, 2]
    finally:
        await contract_store.delete_room(room.id)


class _StoreWithoutTheLookup(InMemoryStore):
    """A store that does not override ``find_room_id_by_binding``: the base fallback."""

    find_room_id_by_binding = ConversationStore.find_room_id_by_binding


@pytest.mark.parametrize("fallback", [False, True])
async def test_a_binding_names_its_sender_for_its_own_channel_only(
    contract_store: ConversationStore, fallback: bool
) -> None:
    """RFC §10.4 step 1, §14.1: the newest room whose binding of this channel
    names the sender by their address or their identity, the room id breaking
    a tie, among the statuses and the organization the filter names, the same
    in every store."""
    store = _StoreWithoutTheLookup() if fallback else contract_store
    if fallback and not isinstance(contract_store, InMemoryStore):
        pytest.skip("the fallback runs over the in-memory store")
    channel, other = f"sms-{uuid4().hex}", f"sms-{uuid4().hex}"
    t0 = datetime(2026, 10, 8, 12, tzinfo=UTC)
    tag = uuid4().hex
    rooms = [
        (Room(id=f"a-{tag}", created_at=t0), channel, "alice"),
        (Room(id=f"b-{tag}", created_at=t0 + timedelta(seconds=1)), channel, "alice"),
        (Room(id=f"c-{tag}", created_at=t0 + timedelta(seconds=1)), channel, "alice"),
        (Room(id=f"d-{tag}", created_at=t0 + timedelta(seconds=2)), channel, "bob"),
        (Room(id=f"e-{tag}", created_at=t0 + timedelta(seconds=3)), other, "alice"),
        (
            Room(id=f"f-{tag}", created_at=t0 + timedelta(seconds=4), status=RoomStatus.CLOSED),
            channel,
            "alice",
        ),
        (
            Room(id=f"g-{tag}", created_at=t0 + timedelta(seconds=5), status=RoomStatus.PAUSED),
            channel,
            "id-alice",
        ),
    ]
    for room, channel_id, sender in rooms:
        await store.create_room(room)
        await store.add_binding(
            ChannelBinding(
                room_id=room.id,
                channel_id=channel_id,
                channel_type=ChannelType.SMS,
                participant_id=sender,
            )
        )
    active = RoomFilter(statuses=[RoomStatus.ACTIVE])
    open_rooms = RoomFilter(statuses=[RoomStatus.ACTIVE, RoomStatus.PAUSED])
    try:
        assert await store.find_room_id_by_binding(channel, "alice", None, active) == f"c-{tag}"
        assert await store.find_room_id_by_binding(channel, "alice") == f"f-{tag}"
        assert (
            await store.find_room_id_by_binding(channel, "alice", "id-alice", open_rooms)
            == f"g-{tag}"
        )
        assert (
            await store.find_room_id_by_binding(channel, "alice", "id-alice", active) == f"c-{tag}"
        )
        assert await store.find_room_id_by_binding(channel, "bob", None, active) == f"d-{tag}"
        assert await store.find_room_id_by_binding(other, "bob", None, active) is None
        assert await store.find_room_id_by_binding(channel, "carol") is None
    finally:
        for room, _channel_id, _sender in rooms:
            await store.delete_room(room.id)


async def test_a_whole_float_reads_back_as_its_store_s_json_holds_it(
    contract_store: ConversationStore, request: pytest.FixtureRequest
) -> None:
    """RFC §5.7: a float under a binding's recipient key is no recipient,
    and is found by no lookup; a store whose JSON form cannot tell a whole
    float from an integer reads it back as that integer, a recipient then:
    Postgres's ``jsonb`` does for one of magnitude 1e16 or more, which JSON
    writes in exponent form (``1e+16``)."""
    key = "telegram_chat_id"
    on_postgres = request.node.callspec.params["contract_store"] == "postgres"
    room = await contract_store.create_room(Room(id=uuid4().hex))
    try:
        for value in (1e16, 15550000001.0):
            await contract_store.add_binding(
                ChannelBinding(
                    room_id=room.id,
                    channel_id="tg",
                    channel_type="telegram",
                    metadata={key: value},
                )
            )
            back = await contract_store.get_binding(room.id, "tg")
            assert back is not None
            as_integer = on_postgres and value >= 1e16
            held = back.metadata[key]
            assert (type(held), held) == ((int, 10**16) if as_integer else (float, value))
            assert written_recipient(back.metadata, key) == (10**16 if as_integer else None)
            found = await contract_store.find_room_id_by_binding(
                "tg", str(int(value)), recipient_key=key
            )
            assert (found == room.id) is as_integer
            await contract_store.remove_binding(room.id, "tg")
    finally:
        await contract_store.delete_room(room.id)


@pytest.mark.parametrize("fallback", [False, True])
async def test_a_binding_naming_no_one_names_its_recipient(
    contract_store: ConversationStore, fallback: bool
) -> None:
    """RFC §5.7, §10.4 step 1: a binding stored with a recipient and no
    correspondent names its recipient, a string or an integer under the key
    the caller passes; a group binding, and one naming a correspondent,
    do not name their recipient, and an empty or blank string, or a float,
    is none. An integer is the address its digits write: ``4242`` and
    ``"4242"`` name the same one."""
    store = _StoreWithoutTheLookup() if fallback else contract_store
    if fallback and not isinstance(contract_store, InMemoryStore):
        pytest.skip("the fallback runs over the in-memory store")
    channel, tag = f"chat-{uuid4().hex}", uuid4().hex
    t0 = datetime(2026, 10, 8, 12, tzinfo=UTC)
    stored = [
        (f"a-{tag}", {"chat": "alice"}, None, False),
        (f"b-{tag}", {"chat": 4242}, None, False),
        (f"c-{tag}", {"chat": "bob"}, None, True),
        (f"d-{tag}", {"chat": "carol"}, "dave", False),
        (f"e-{tag}", {"other": "erin"}, None, False),
        (f"f-{tag}", {"chat": ""}, None, False),
        (f"g-{tag}", {"chat": "  "}, None, False),
        (f"h-{tag}", {"chat": 4243.0}, None, False),
        (f"i-{tag}", {"chat": 2.5}, None, False),
        (f"j-{tag}", {"chat": "4242"}, None, False),
    ]
    for offset, (room_id, metadata, named, group) in enumerate(stored):
        await store.create_room(Room(id=room_id, created_at=t0 + timedelta(seconds=offset)))
        await store.add_binding(
            ChannelBinding(
                room_id=room_id,
                channel_id=channel,
                channel_type=ChannelType.TELEGRAM,
                participant_id=named,
                group=group,
                metadata=metadata,
            )
        )

    async def found(sender: str, key: str | None = "chat") -> str | None:
        return await store.find_room_id_by_binding(channel, sender, None, recipient_key=key)

    try:
        assert await found("alice") == f"a-{tag}"
        assert await found("alice", None) is None
        assert await found("4242") == f"j-{tag}"
        assert await found("bob") is None
        assert await found("carol") is None
        assert await found("dave") == f"d-{tag}"
        assert await found("erin") is None
        assert await found("") is None
        assert await found("  ") is None
        assert await found("4243.0") is None
        assert await found("4243") is None
        assert await found("2.5") is None
        await store.delete_room(f"j-{tag}")
        assert await found("4242") == f"b-{tag}"
    finally:
        for room_id, *_ in stored:
            await store.delete_room(room_id)


@pytest.mark.parametrize("fallback", [False, True])
async def test_the_rooms_of_a_channel_by_status_and_group(
    contract_store: ConversationStore, fallback: bool
) -> None:
    """RFC §10.4 step 3 reads the ACTIVE rooms and the PAUSED rooms whose
    binding of the channel is ``group``: every store keeps a room by its
    status and by whether its binding of the channel is a group."""
    store = _StoreWithoutTheRoutingLookups() if fallback else contract_store
    if fallback and not isinstance(contract_store, InMemoryStore):
        pytest.skip("the fallback runs over the in-memory store")
    channel, tag = f"sms-{uuid4().hex}", uuid4().hex
    t0 = datetime(2026, 10, 8, 12, tzinfo=UTC)
    rooms = [
        (f"a-{tag}", RoomStatus.ACTIVE, False),
        (f"b-{tag}", RoomStatus.PAUSED, True),
        (f"c-{tag}", RoomStatus.PAUSED, False),
        (f"d-{tag}", RoomStatus.ACTIVE, True),
    ]
    for offset, (room_id, status, group) in enumerate(rooms):
        await store.create_room(
            Room(id=room_id, status=status, created_at=t0 + timedelta(seconds=offset))
        )
        await store.add_binding(
            ChannelBinding(
                room_id=room_id, channel_id=channel, channel_type=ChannelType.SMS, group=group
            )
        )
    paused = RoomFilter(statuses=[RoomStatus.PAUSED])
    try:
        assert await store.find_room_ids_by_channel(channel, paused, 10, group=True) == [
            f"b-{tag}"
        ]
        assert await store.find_room_ids_by_channel(channel, paused, 10, group=False) == [
            f"c-{tag}"
        ]
        assert await store.find_room_ids_by_channel(channel, None, 10, group=True) == [
            f"b-{tag}",
            f"d-{tag}",
        ]
        assert await store.find_room_ids_by_channel(
            channel, RoomFilter(statuses=[RoomStatus.ACTIVE, RoomStatus.PAUSED]), 3
        ) == [f"a-{tag}", f"b-{tag}", f"c-{tag}"]
    finally:
        for room_id, *_ in rooms:
            await store.delete_room(room_id)


async def test_step_three_gives_the_same_answer_in_every_store(
    contract_store: ConversationStore,
) -> None:
    """RFC §10.4: what the one room bound to a channel received decides who it
    admits, whatever the backend."""
    channel = f"sms-{uuid4().hex}"
    room = await contract_store.create_room(Room(id=uuid4().hex))
    binding = ChannelBinding(room_id=room.id, channel_id=channel, channel_type=ChannelType.SMS)
    await contract_store.add_binding(binding)
    router = DefaultInboundRoomRouter(contract_store)

    async def routes(sender: str) -> str | None:
        return await router.route(channel, ChannelType.SMS, participant_id=sender)

    try:
        assert await routes("bob") == room.id
        await contract_store.commit_event(
            room.id,
            make_event(room_id=room.id, channel_id=channel, participant_id="alice"),
        )
        assert await routes("alice") == room.id
        assert await routes("bob") is None
        await contract_store.update_binding(binding.model_copy(update={"group": True}))
        assert await routes("bob") == room.id
    finally:
        await contract_store.delete_room(room.id)


class _StoreWithoutTheParticipantLookup(InMemoryStore):
    """A store that does not override ``find_room_id_by_participant``."""

    find_room_id_by_participant = ConversationStore.find_room_id_by_participant


@pytest.mark.parametrize("fallback", [False, True])
async def test_a_participant_record_finds_its_room_never_a_binding(
    contract_store: ConversationStore, fallback: bool
) -> None:
    """RFC §10.4 step 1, second half, §14.1: the newest room holding a
    participant reached through the channel, whatever its status, whose id or
    identity is the sender's address or identity, the room id breaking a tie;
    a binding naming them is not one, nor a participant reached elsewhere."""
    store = _StoreWithoutTheParticipantLookup() if fallback else contract_store
    if fallback and not isinstance(contract_store, InMemoryStore):
        pytest.skip("the fallback runs over the in-memory store")
    t0 = datetime(2026, 10, 8, 12, tzinfo=UTC)
    tag = uuid4().hex
    who = f"alice-{tag}"
    rooms = [
        Room(id=f"a-{tag}", created_at=t0),
        Room(id=f"b-{tag}", created_at=t0 + timedelta(seconds=1)),
        Room(id=f"c-{tag}", created_at=t0 + timedelta(seconds=1)),
        Room(id=f"d-{tag}", created_at=t0 + timedelta(seconds=2), status=RoomStatus.CLOSED),
        Room(id=f"e-{tag}", created_at=t0 + timedelta(seconds=3)),
        Room(id=f"f-{tag}", created_at=t0 + timedelta(seconds=4)),
        Room(id=f"g-{tag}", created_at=t0 + timedelta(seconds=5), status=RoomStatus.PAUSED),
    ]
    for room in rooms:
        await store.create_room(room)
    for room in rooms[:4]:
        await store.add_participant(
            Participant(id=who, room_id=room.id, channel_id="sms", status=ParticipantStatus.LEFT)
        )
    await store.add_binding(
        ChannelBinding(
            room_id=f"e-{tag}", channel_id="sms", channel_type=ChannelType.SMS, participant_id=who
        )
    )
    await store.add_participant(Participant(id=who, room_id=f"f-{tag}", channel_id="web"))
    await store.add_participant(
        Participant(id="member-7", identity_id=f"id-{tag}", room_id=f"g-{tag}", channel_id="sms")
    )
    active = RoomFilter(statuses=[RoomStatus.ACTIVE])
    open_rooms = RoomFilter(statuses=[RoomStatus.ACTIVE, RoomStatus.PAUSED])
    try:
        assert await store.find_room_id_by_participant("sms", who, None, active) == f"c-{tag}"
        assert await store.find_room_id_by_participant("sms", who) == f"d-{tag}"
        assert await store.find_room_id_by_participant("web", who) == f"f-{tag}"
        assert (
            await store.find_room_id_by_participant("sms", who, f"id-{tag}", open_rooms)
            == f"g-{tag}"
        )
        assert (
            await store.find_room_id_by_participant("sms", who, f"id-{tag}", active) == f"c-{tag}"
        )
        assert await store.find_room_id_by_participant("sms", f"bob-{tag}") is None
    finally:
        for room in rooms:
            await store.delete_room(room.id)


class _StoreWithoutTheRoutingLookups(InMemoryStore):
    """A store that overrides none of the routing lookups: the base fallbacks,
    over a single-room ``find_room_id_by_channel`` of its own."""

    find_room_id_by_binding = ConversationStore.find_room_id_by_binding
    find_room_id_by_participant = ConversationStore.find_room_id_by_participant
    find_room_ids_by_channel = ConversationStore.find_room_ids_by_channel

    async def find_room_id_by_channel(
        self, channel_id: str, status: str | None = None
    ) -> str | None:
        statuses = None if status is None else [RoomStatus(status)]
        found = await InMemoryStore.find_room_ids_by_channel(
            self, channel_id, RoomFilter(statuses=statuses), limit=1
        )
        return found[0] if found else None


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("step", ["binding", "participant", "one-room"])
async def test_the_default_router_reads_the_organizations_rooms_only(
    contract_store: ConversationStore, fallback: bool, step: str
) -> None:
    """RFC §10.4: the default strategy searches the caller's organization
    only, every room when the call names none. A newer room of another
    tenant neither wins over the organization's own nor hides it, and does
    not make the channel's one room of the organization ambiguous."""
    store = _StoreWithoutTheRoutingLookups() if fallback else contract_store
    if fallback and not isinstance(contract_store, InMemoryStore):
        pytest.skip("the fallback runs over the in-memory store")
    channel, tag = f"sms-{uuid4().hex}", uuid4().hex
    sender = f"alice-{tag}"
    t0 = datetime(2026, 10, 8, 12, tzinfo=UTC)
    rooms = [
        Room(id=f"acme-{tag}", organization_id="acme", created_at=t0),
        Room(id=f"globex-{tag}", organization_id="globex", created_at=t0 + timedelta(seconds=1)),
    ]
    for room in rooms:
        await store.create_room(room)
        await store.add_binding(
            ChannelBinding(
                room_id=room.id,
                channel_id=channel,
                channel_type=ChannelType.SMS,
                participant_id=sender if step == "binding" else None,
            )
        )
        if step == "participant":
            await store.add_participant(
                Participant(id=sender, room_id=room.id, channel_id=channel)
            )
    router = DefaultInboundRoomRouter(store)

    async def routes(organization_id: str | None) -> str | None:
        return await router.route(
            channel, ChannelType.SMS, participant_id=sender, organization_id=organization_id
        )

    try:
        assert await routes("acme") == f"acme-{tag}"
        assert await routes("globex") == f"globex-{tag}"
        assert await routes("initech") is None
        if not fallback:
            # Unscoped, both rooms are candidates: the newest is the sender's
            # (step 1), and two rooms bound to the channel make step 3
            # ambiguous, which the unscoped fallback cannot tell (it reads
            # one room).
            assert await routes(None) == (None if step == "one-room" else f"globex-{tag}")
    finally:
        for room in rooms:
            await store.delete_room(room.id)


def _edit_of(target: RoomEvent, body: str) -> tuple[RoomEvent, RoomEvent]:
    """A DELIVERED edit of *target*, and *target* as its commit writes it."""
    new = TextContent(body=body)
    edit = make_event(room_id=target.room_id, status=EventStatus.DELIVERED).model_copy(
        update={
            "type": EventType.EDIT,
            "content": EditContent(target_event_id=target.id, new_content=new),
        }
    )
    edited = target.model_copy(update={"content": new, "metadata": {"edited": True}})
    return edit, edited


async def test_a_change_commits_with_its_target_or_not_at_all(
    contract_store: ConversationStore,
) -> None:
    """RFC §14.3: a DELIVERED edit, the room's counters and its target's
    update are one transaction, and a target the room no longer holds, or
    another room's, fails the whole commit."""
    room = await contract_store.create_room(Room(id=uuid4().hex))
    other = await contract_store.create_room(Room(id=uuid4().hex))
    try:
        target = await contract_store.commit_event(room.id, make_event(room_id=room.id))
        edit, edited = _edit_of(target, "v2")

        committed = await contract_store.commit_event(room.id, edit, target=edited)

        stored = await contract_store.get_event(target.id)
        assert stored is not None
        assert (stored.content, stored.metadata) == (TextContent(body="v2"), {"edited": True})
        assert await contract_store.get_event(committed.id) is not None

        foreign = await contract_store.commit_event(other.id, make_event(room_id=other.id))
        for gone in (make_event(room_id=room.id), foreign.model_copy(update={"room_id": room.id})):
            orphan, orphan_target = _edit_of(gone, "v3")
            with pytest.raises(EventNotFoundError):
                await contract_store.commit_event(room.id, orphan, target=orphan_target)
            assert await contract_store.get_event(orphan.id) is None
        kept = await contract_store.get_event(foreign.id)
        assert kept is not None and kept.content == foreign.content
        after = await contract_store.get_room(room.id)
        assert after is not None
        assert (after.event_count, after.latest_index) == (2, committed.index)
    finally:
        await contract_store.delete_room(room.id)
        await contract_store.delete_room(other.id)


def _delete_of(target: RoomEvent) -> RoomEvent:
    """A DELIVERED delete of *target*."""
    return make_event(room_id=target.room_id, status=EventStatus.DELIVERED).model_copy(
        update={"type": EventType.DELETE, "content": DeleteContent(target_event_id=target.id)}
    )


@pytest.mark.parametrize("cascade", [True, False])
async def test_a_hard_delete_takes_every_removed_event_s_changes(
    contract_store: ConversationStore, cascade: bool
) -> None:
    """RFC §10.3, §14.1: a hard delete removes its event, its thread replies
    unless told not to, and the edits and deletes of every event it removes
    (an edit holds its target's corrected text), and returns them as stored:
    the root, its replies, then the changes, in index order. A change of one
    of those changes is no change of an event it removes, and stays."""
    room = await contract_store.create_room(Room(id=uuid4().hex))
    try:
        store = contract_store
        root = await store.commit_event(room.id, make_event(room_id=room.id, body="root"))
        reply = await store.commit_event(
            room.id, make_event(room_id=room.id, body="reply", parent_event_id=root.id)
        )
        other = await store.commit_event(room.id, make_event(room_id=room.id, body="other"))
        edit, edited = _edit_of(root, "corrected")
        edit = await store.commit_event(room.id, edit, target=edited)
        # A change of a change, as a store may hold one (none the pipeline
        # accepts, RFC §10.3 rule 2): committed alone, no target written.
        edit_of_edit = await store.commit_event(room.id, _edit_of(edit, "again")[0])
        unsaid = await store.commit_event(room.id, _delete_of(reply))
        kept_edit, kept_edited = _edit_of(other, "other, corrected")
        kept_edit = await store.commit_event(room.id, kept_edit, target=kept_edited)
        as_stored = await store.get_event(root.id)

        removed = await store.delete_event(room.id, root.id, cascade_replies=cascade)

        expected = [root, reply, edit, unsaid] if cascade else [root, edit]
        assert [e.id for e in removed] == [e.id for e in expected]
        assert removed[0] == as_stored
        left = {e.id for e in await store.list_events(room.id)}
        kept = {other.id, kept_edit.id, edit_of_edit.id}
        assert left == kept | (set() if cascade else {reply.id, unsaid.id})
        assert await store.delete_event(room.id, root.id) == []
        assert await store.delete_event(uuid4().hex, other.id) == []
    finally:
        await contract_store.delete_room(room.id)


async def test_a_delivery_record_is_written_in_its_json_form(
    contract_store: ConversationStore,
) -> None:
    """RFC §1.4 (RMK-2543): ``record_delivery_results`` writes the results
    in their JSON form, as each write of an event does: a datetime as its
    text, read back the same from each store. One holding a value with no
    JSON form is refused, nothing written, naming the member and its type,
    never the value. The in-memory store kept the objects, SQLite failed on
    one, and Postgres refused it with the value in its error."""
    room = await contract_store.create_room(Room(id=uuid4().hex))
    try:
        target = await contract_store.commit_event(room.id, make_event(room_id=room.id))
        at = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)

        await contract_store.record_delivery_results(room.id, target.id, {"sms": {"at": at}})
        with pytest.raises(ValueError) as refused:
            await contract_store.record_delivery_results(
                room.id, target.id, {"sms": {"token": _Secret()}}
            )

        stored = await contract_store.get_event(target.id)
        assert stored is not None
        assert repr(stored.delivery_results) == repr({"sms": {"at": "2026-01-02T03:04:05Z"}})
        assert str(refused.value) == (
            "an event's delivery_results holds a value of type _Secret, which has no JSON form"
        )
    finally:
        await contract_store.delete_room(room.id)


async def test_only_a_delivery_record_writes_the_results(
    contract_store: ConversationStore,
) -> None:
    """RFC §10.3, §10.5, §14.3: an event is committed with the delivery
    results it brings. Once stored, the record of a delivery set writes its
    results on the event as stored, replacing the map, never the event as it
    stood at its commit: an edit or a delete committed since stands. It alone
    writes them: a rewrite of the row (``update_event``, a change's target, a
    target written alone) keeps the results stored, whatever its copy
    carries."""
    room = await contract_store.create_room(Room(id=uuid4().hex))
    record_results = contract_store.record_delivery_results

    try:
        brought = {"sms": {"status": "delivered"}, "web": {"status": "delivered"}}
        target = await contract_store.commit_event(
            room.id, make_event(room_id=room.id, delivery_results=brought)
        )
        committed = await contract_store.get_event(target.id)
        assert committed is not None and committed.delivery_results == brought
        edit, edited = _edit_of(target, "corrected")
        await contract_store.commit_event(room.id, edit, target=edited)
        results = {"sms": {"status": "failed", "error": "provider down"}}

        await record_results(room.id, target.id, results)
        await record_results(uuid4().hex, target.id, {"x": {}})

        stored = await contract_store.get_event(target.id)
        assert stored is not None
        assert (stored.content, stored.metadata) == (
            TextContent(body="corrected"),
            {"edited": True},
        )
        assert stored.delivery_results == results

        stale = {"delivery_results": {"web": {"status": "delivered"}}}
        await contract_store.update_event(
            stored.model_copy(update={**stale, "metadata": {"edited": True, "pinned": True}})
        )
        again, again_edited = _edit_of(stored, "corrected twice")
        await contract_store.commit_event(
            room.id, again, target=again_edited.model_copy(update=stale)
        )
        await contract_store.write_change_target(
            room.id, again_edited.model_copy(update={**stale, "metadata": {"deleted": True}})
        )

        rewritten = await contract_store.get_event(target.id)
        assert rewritten is not None
        assert (rewritten.content, rewritten.metadata) == (
            TextContent(body="corrected twice"),
            {"deleted": True},
        )
        assert rewritten.delivery_results == results
    finally:
        await contract_store.delete_room(room.id)


# Each member of the record a rewrite writes, with the value it writes over
# the one committed: every member but the id, the room and the delivery
# results.
_REWRITTEN: dict[str, Any] = {
    "type": EventType.SYSTEM,
    "index": 7,
    "channel_data": ChannelData(
        provider="carrier", external_id="ext-2", thread_id="thread-2", extra={"k": "v"}
    ),
    "addressed_to": ["agent-a", "agent-b"],
    "correlation_id": "corr-2",
    "chain_depth": 3,
    "response_visibility": "agent-a",
    "created_at": datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC),
}


@pytest.mark.parametrize("door", ["update_event", "a change's target", "a target written alone"])
async def test_a_rewrite_writes_the_whole_record(
    contract_store: ConversationStore, door: str
) -> None:
    """RFC §14.1, §14.3: a rewrite of an event's row, ``update_event`` or a
    change's target, writes the whole record, its source's direction, its
    channel data, its links and its index among it; only the delivery
    results stay. The index it moves the event to is held like any other
    (RFC §8.1): the room's next event comes past it."""
    store = contract_store
    room = await store.create_room(Room(id=uuid4().hex))
    try:
        target = await store.commit_event(room.id, make_event(room_id=room.id, body="v1"))
        other = await store.commit_event(room.id, make_event(room_id=room.id, body="other"))
        source = target.source.model_copy(update={"direction": EventDirection.OUTBOUND})
        members = {
            **_REWRITTEN,
            "source": source,
            "responds_to": other.id,
            "parent_event_id": other.id,
        }
        if door == "update_event":
            await store.update_event(target.model_copy(update=members))
        elif door == "a change's target":
            edit, edited = _edit_of(target, "v2")
            await store.commit_event(room.id, edit, target=edited.model_copy(update=members))
        else:
            await store.write_change_target(room.id, target.model_copy(update=members))

        stored = await store.get_event(target.id)
        later = await store.commit_event(room.id, make_event(room_id=room.id, body="later"))
        assert stored is not None
        assert {name: getattr(stored, name) for name in members} == members
        assert later.index > members["index"]
    finally:
        await store.delete_room(room.id)


async def test_an_update_naming_another_room_than_its_event_s_is_refused(
    contract_store: ConversationStore,
) -> None:
    """RFC §14.1, §14.3: ``update_event`` rewrites an event in the room that
    holds it; one naming another room is refused as an event that room does
    not hold, and the event stays where it is, as it was."""
    store = contract_store
    room = await store.create_room(Room(id=uuid4().hex))
    other = await store.create_room(Room(id=uuid4().hex))
    try:
        event = await store.commit_event(room.id, make_event(room_id=room.id, body="v1"))
        moved = event.model_copy(update={"room_id": other.id, "content": TextContent(body="v2")})

        with pytest.raises(EventNotFoundError):
            await store.update_event(moved)

        stored = await store.get_event(event.id)
        assert stored is not None
        assert (stored.room_id, stored.content) == (room.id, TextContent(body="v1"))
        assert [e.id for e in await store.list_events(room.id)] == [event.id]
        assert await store.list_events(other.id) == []
    finally:
        await store.delete_room(room.id)
        await store.delete_room(other.id)


@pytest.mark.parametrize("door", ["update_event", "a change's target", "a target written alone"])
async def test_a_rewrite_onto_an_index_another_event_holds_is_refused(
    contract_store: ConversationStore, door: str
) -> None:
    """RFC §8.1, §14.3: an index another event holds in the room is refused
    to a rewrite as to an insert, nothing of it written: a change's commit
    fails whole."""
    store = contract_store
    room = await store.create_room(Room(id=uuid4().hex))
    try:
        target = await store.commit_event(room.id, make_event(room_id=room.id, body="v1"))
        other = await store.commit_event(room.id, make_event(room_id=room.id, body="other"))
        onto = {"index": other.index, "content": TextContent(body="v2")}

        with pytest.raises(EventIndexTakenError):
            if door == "update_event":
                await store.update_event(target.model_copy(update=onto))
            elif door == "a change's target":
                edit, edited = _edit_of(target, "v2")
                await store.commit_event(room.id, edit, target=edited.model_copy(update=onto))
            else:
                await store.write_change_target(room.id, target.model_copy(update=onto))

        stored = await store.get_event(target.id)
        assert stored is not None
        assert (stored.index, stored.content) == (target.index, TextContent(body="v1"))
        assert [e.id for e in await store.list_events(room.id)] == [target.id, other.id]
    finally:
        await store.delete_room(room.id)


@pytest.mark.parametrize("index_held_too", [False, True], ids=["key", "key-and-index"])
@pytest.mark.parametrize("door", ["update_event", "a change's target", "a target written alone"])
async def test_a_rewrite_onto_a_key_another_event_holds_is_refused(
    contract_store: ConversationStore, door: str, index_held_too: bool
) -> None:
    """RFC §13.4, §14.3: a key its channel holds in the room for another
    event is refused to a rewrite as to an insert, one event per key, nothing
    of the rewrite written: a change's commit fails whole. A rewrite onto an
    index another event holds too is refused for its key, the key first in
    every store (RMK-2557)."""
    store = contract_store
    room = await store.create_room(Room(id=uuid4().hex))
    try:
        await store.commit_event(room.id, make_event(room_id=room.id, idempotency_key="k1"))
        target = await store.commit_event(
            room.id, make_event(room_id=room.id, body="v1", idempotency_key="k2")
        )
        onto: dict[str, Any] = {"idempotency_key": "k1", "content": TextContent(body="v2")}
        if index_held_too:
            onto["index"] = 0

        with pytest.raises(IdempotencyKeyTakenError):
            if door == "update_event":
                await store.update_event(target.model_copy(update=onto))
            elif door == "a change's target":
                edit, edited = _edit_of(target, "v2")
                await store.commit_event(room.id, edit, target=edited.model_copy(update=onto))
            else:
                await store.write_change_target(room.id, target.model_copy(update=onto))

        stored = await store.get_event(target.id)
        assert stored is not None
        assert (stored.idempotency_key, stored.index, stored.content) == (
            "k2",
            1,
            TextContent(body="v1"),
        )
    finally:
        await store.delete_room(room.id)


# An index past what a SQL store's database holds: SQLite's 64-bit INTEGER,
# and Postgres's 32-bit one with it.
_PAST_64_BITS = 2**63 + 4242

# What each SQL store says, per write, of such an index (RMK-2578): its record
# or its column, then Postgres's SQLSTATE or the class SQLite's driver raised.
_INDEX_REFUSALS: dict[str, tuple[str, str]] = {
    "add_event": ("an event", "an event's index"),
    "update_event": ("an event's index", "an event's index"),
    "a change's target": ("an event's index", "an event's index"),
    "write_change_target": ("an event's index", "an event's index"),
    "advance_delivered_index": ("a room", "a room"),
    "list_events after it": ("an event", "an event"),
}


async def _with_an_index_past_64_bits(store: ConversationStore, room_id: str, door: str) -> object:
    kept = (await store.list_events(room_id))[0]
    moved = kept.model_copy(update={"index": _PAST_64_BITS})
    if door == "add_event":
        return await store.add_event(make_event(room_id=room_id, index=_PAST_64_BITS))
    if door == "update_event":
        return await store.update_event(moved)
    if door == "a change's target":
        edit, edited = _edit_of(kept, "v2")
        return await store.commit_event(
            room_id, edit, target=edited.model_copy(update={"index": _PAST_64_BITS})
        )
    if door == "write_change_target":
        return await store.write_change_target(room_id, moved)
    if door == "advance_delivered_index":
        return await store.advance_delivered_index(room_id, _PAST_64_BITS, force=True)
    return await store.list_events(room_id, after_index=_PAST_64_BITS)


@pytest.mark.parametrize("door", list(_INDEX_REFUSALS))
async def test_an_index_past_the_database_s_integer_is_refused(
    contract_store: ConversationStore, door: str
) -> None:
    """RFC §14.3 (RMK-2578): an index a SQL store's database cannot hold is
    refused as the stores' ``ValueError``, naming the record or its column
    and Postgres's SQLSTATE or the class SQLite's driver raised, never the
    value; nothing is written. sqlite3's ``OverflowError`` escaped."""
    # The bound is the database's: a store with no database, the in-memory
    # one, takes any index, as it takes one past Postgres's 32-bit INTEGER.
    if isinstance(contract_store, InMemoryStore):
        pytest.skip("the bound is the database's: the in-memory store takes any index")
    store = contract_store
    room = await store.create_room(Room(id=uuid4().hex))
    try:
        kept = await store.add_event_auto_index(room.id, make_event(room_id=room.id))
        with pytest.raises(ValueError) as refused:
            await _with_an_index_past_64_bits(store, room.id, door)
        stored = await store.list_events(room.id)
        delivered = await store.get_delivered_index(room.id)
    finally:
        await store.delete_room(room.id)
    on_postgres, on_sqlite = _INDEX_REFUSALS[door]
    words = (
        f"{on_sqlite} holds a value the database refuses (OverflowError)"
        if isinstance(store, SQLiteStore)
        else f"{on_postgres} holds a value the database refuses (22000)"
    )
    error = refused.value
    assert str(error) == words
    assert str(_PAST_64_BITS) not in "".join(traceback.format_exception(error))
    assert (error.__cause__, error.__context__) == (None, None)
    assert ([event.id for event in stored], delivered) == ([kept.id], -1)


# What each SQL store says, per read, of a limit, an offset or a cursor past
# its database's 64-bit integer (RMK-2578): the record it reads.
_BOUND_REFUSALS: dict[str, str] = {
    "list_rooms limit": "a room",
    "list_rooms offset": "a room",
    "find_rooms limit": "a room",
    # Paged in Python by SQLite, which read them with islice's own ValueError
    # (RMK-2581).
    "find_rooms limit with a metadata filter": "a room",
    "find_rooms offset with a metadata filter": "a room",
    "find_room_ids_by_channel limit": "a room",
    "list_events limit": "an event",
    "list_events offset": "an event",
    "list_events before it": "an event",
}


async def _reading_past_64_bits(store: ConversationStore, room_id: str, read: str) -> object:
    reads = {
        "list_rooms limit": lambda: store.list_rooms(limit=_PAST_64_BITS),
        "list_rooms offset": lambda: store.list_rooms(offset=_PAST_64_BITS),
        "find_rooms limit": lambda: store.find_rooms(limit=_PAST_64_BITS),
        "find_rooms limit with a metadata filter": lambda: store.find_rooms(
            metadata_filter={"k": "v"}, limit=_PAST_64_BITS
        ),
        "find_rooms offset with a metadata filter": lambda: store.find_rooms(
            metadata_filter={"k": "v"}, offset=_PAST_64_BITS
        ),
        "find_room_ids_by_channel limit": lambda: store.find_room_ids_by_channel(
            "ch1", limit=_PAST_64_BITS
        ),
        "list_events limit": lambda: store.list_events(room_id, limit=_PAST_64_BITS),
        "list_events offset": lambda: store.list_events(room_id, offset=_PAST_64_BITS),
        "list_events before it": lambda: store.list_events(room_id, before_index=_PAST_64_BITS),
    }
    return await reads[read]()


@pytest.mark.parametrize("read", list(_BOUND_REFUSALS))
async def test_a_read_bound_past_the_database_s_integer_is_refused(
    contract_store: ConversationStore, read: str
) -> None:
    """RFC §14.3 (RMK-2578): a limit, an offset or a cursor a SQL store's
    database cannot hold is refused as the stores' ``ValueError``, naming
    the record it reads and Postgres's SQLSTATE or the class SQLite's driver
    raised, never the value. ``list_rooms`` let asyncpg's error, quoting the
    value, and sqlite3's ``OverflowError`` escape."""
    # The bound is the database's: a store with no database, the in-memory
    # one, reads with any bound.
    if isinstance(contract_store, InMemoryStore):
        pytest.skip("the bound is the database's: the in-memory store reads with any bound")
    store = contract_store
    room = await store.create_room(Room(id=uuid4().hex))
    try:
        with pytest.raises(ValueError) as refused:
            await _reading_past_64_bits(store, room.id, read)
    finally:
        await store.delete_room(room.id)
    code = "OverflowError" if isinstance(store, SQLiteStore) else "22000"
    error = refused.value
    assert str(error) == f"{_BOUND_REFUSALS[read]} holds a value the database refuses ({code})"
    assert str(_PAST_64_BITS) not in "".join(traceback.format_exception(error))
    assert (error.__cause__, error.__context__) == (None, None)


# Each read that takes a limit or an offset given a negative one, and the
# argument its refusal names (RMK-2582): whatever the mode, an offset a cursor
# ignores included, and through the reads built on list_events.
_NEGATIVE_BOUNDS: dict[str, str] = {
    "list_rooms limit": "limit",
    "list_rooms offset": "offset",
    "find_rooms limit": "limit",
    "find_rooms offset": "offset",
    "find_rooms limit with a metadata filter": "limit",
    "find_rooms offset with a metadata filter": "offset",
    "find_room_ids_by_channel limit": "limit",
    "find_room_ids_by_channel limit, the base lookup": "limit",
    "list_events limit": "limit",
    "list_events offset": "offset",
    "list_events offset, newest first": "offset",
    "list_events offset under a cursor": "offset",
    "list_events limit before a cursor": "limit",
    "get_conversation limit": "limit",
    "get_timeline limit": "limit",
}


async def _reading_a_negative_bound(store: ConversationStore, room_id: str, read: str) -> object:
    reads = {
        "list_rooms limit": lambda: store.list_rooms(limit=-1),
        "list_rooms offset": lambda: store.list_rooms(offset=-1),
        "find_rooms limit": lambda: store.find_rooms(limit=-1),
        "find_rooms offset": lambda: store.find_rooms(offset=-1),
        "find_rooms limit with a metadata filter": lambda: store.find_rooms(
            metadata_filter={"k": "v"}, limit=-1
        ),
        "find_rooms offset with a metadata filter": lambda: store.find_rooms(
            metadata_filter={"k": "v"}, offset=-1
        ),
        "find_room_ids_by_channel limit": lambda: store.find_room_ids_by_channel("ch1", limit=-1),
        "find_room_ids_by_channel limit, the base lookup": lambda: (
            _StoreWithoutTheRoutingLookups().find_room_ids_by_channel("ch1", limit=-1)
        ),
        "list_events limit": lambda: store.list_events(room_id, limit=-1),
        "list_events offset": lambda: store.list_events(room_id, offset=-1),
        "list_events offset, newest first": lambda: store.list_events(
            room_id, offset=-1, newest_first=True
        ),
        "list_events offset under a cursor": lambda: store.list_events(
            room_id, offset=-1, after_index=0
        ),
        "list_events limit before a cursor": lambda: store.list_events(
            room_id, limit=-1, before_index=1
        ),
        "get_conversation limit": lambda: store.get_conversation(room_id, limit=-1),
        "get_timeline limit": lambda: store.get_timeline(room_id, limit=-1),
    }
    return await reads[read]()


@pytest.mark.parametrize("read", list(_NEGATIVE_BOUNDS))
async def test_a_negative_read_bound_is_refused(
    contract_store: ConversationStore, read: str
) -> None:
    """RFC §14.1 (RMK-2582): a negative limit or offset is refused before
    anything is read, with ``ValueError`` naming the argument, by every
    store and whatever the pagination mode, an offset a cursor ignores
    included. The in-memory store sliced with it, SQLite read it as no
    bound and Postgres refused it in a write's words, "a room holds a
    value the database refuses (2201W)"."""
    if read.endswith("the base lookup") and not isinstance(contract_store, InMemoryStore):
        pytest.skip("the base lookup runs over the in-memory store")
    store = contract_store
    room = await store.create_room(Room(id=uuid4().hex))
    try:
        await store.add_event_auto_index(room.id, make_event(room_id=room.id))
        with pytest.raises(ValueError) as refused:
            await _reading_a_negative_bound(store, room.id, read)
    finally:
        await store.delete_room(room.id)
    argument = _NEGATIVE_BOUNDS[read]
    assert str(refused.value) == f"{argument} must not be negative, got -1"


@pytest.mark.parametrize("room_filter", [None, RoomFilter(organization_id="acme")])
async def test_the_base_room_ids_lookup_keeps_to_its_limit(room_filter: RoomFilter | None) -> None:
    """The base ``find_room_ids_by_channel``, over a store's single lookup
    when the filter names one status at most, no organization and no
    group, returned that lookup's room whatever the limit: ``limit=0``
    gave one id (RMK-2582). It keeps to the limit on both of its paths."""
    store = _StoreWithoutTheRoutingLookups()
    await store.create_room(Room(id="r1", organization_id="acme"))
    await store.add_binding(
        ChannelBinding(room_id="r1", channel_id="ch1", channel_type=ChannelType.SMS)
    )

    found = [
        await store.find_room_ids_by_channel("ch1", room_filter, limit=limit) for limit in (0, 1)
    ]

    assert found == [[], ["r1"]]


async def test_a_rewrite_to_a_free_key_moves_the_event_s_key(
    contract_store: ConversationStore,
) -> None:
    """RFC §13.4, §14.1: a rewrite that gives its event another key its
    channel holds for no event moves the event's key: the new one finds the
    event, by its channel and in the whole room, and the old one is free
    again for another event."""
    store = contract_store
    room = await store.create_room(Room(id=uuid4().hex))
    try:
        event = await store.commit_event(
            room.id, make_event(room_id=room.id, idempotency_key="k1")
        )
        await store.update_event(event.model_copy(update={"idempotency_key": "k2"}))

        found = {
            (key, channel): await store.check_idempotency(room.id, key, channel_id=channel)
            for key in ("k1", "k2")
            for channel in ("ch1", None)
        }
        assert found == {
            ("k1", "ch1"): False,
            ("k1", None): False,
            ("k2", "ch1"): True,
            ("k2", None): True,
        }
        keyed = await store.get_event_by_idempotency_key(room.id, "k2", channel_id="ch1")
        assert keyed is not None and keyed.id == event.id
        again = await store.commit_event(
            room.id, make_event(room_id=room.id, idempotency_key="k1")
        )
        assert await store.get_event_by_idempotency_key(room.id, "k1", channel_id="ch1") == again
    finally:
        await store.delete_room(room.id)


async def test_a_change_under_the_key_its_target_takes_is_refused(
    contract_store: ConversationStore,
) -> None:
    """RFC §13.4, §14.3: a change whose own key is the one its commit gives
    its target, under the same channel, would leave two events under one
    key: the whole commit is refused, nothing of it written."""
    store = contract_store
    room = await store.create_room(Room(id=uuid4().hex))
    try:
        target = await store.commit_event(
            room.id, make_event(room_id=room.id, body="v1", idempotency_key="k1")
        )
        edit, edited = _edit_of(target, "v2")
        edit = edit.model_copy(update={"idempotency_key": "k2"})

        with pytest.raises(IdempotencyKeyTakenError):
            await store.commit_event(
                room.id, edit, target=edited.model_copy(update={"idempotency_key": "k2"})
            )

        stored = await store.get_event(target.id)
        assert stored is not None
        assert (stored.idempotency_key, stored.content) == ("k1", TextContent(body="v1"))
        assert [e.id for e in await store.list_events(room.id)] == [target.id]
    finally:
        await store.delete_room(room.id)


async def test_a_change_takes_the_key_its_target_gives_up_in_its_commit(
    contract_store: ConversationStore,
) -> None:
    """RFC §13.4, §14.3: a change's commit is one write, and at its end each
    key is held by one event: a change under the key its target gives up in
    that commit takes it, and the target holds its new one."""
    store = contract_store
    room = await store.create_room(Room(id=uuid4().hex))
    try:
        target = await store.commit_event(
            room.id, make_event(room_id=room.id, body="v1", idempotency_key="k1")
        )
        edit, edited = _edit_of(target, "v2")

        committed = await store.commit_event(
            room.id,
            edit.model_copy(update={"idempotency_key": "k1"}),
            target=edited.model_copy(update={"idempotency_key": "k9"}),
        )

        by_k1 = await store.get_event_by_idempotency_key(room.id, "k1", channel_id="ch1")
        by_k9 = await store.get_event_by_idempotency_key(room.id, "k9", channel_id="ch1")
        assert by_k1 is not None and by_k1.id == committed.id
        assert by_k9 is not None
        assert (by_k9.id, by_k9.content) == (target.id, TextContent(body="v2"))
    finally:
        await store.delete_room(room.id)


@pytest.mark.parametrize(
    ("change_key", "target_is", "refused", "named"),
    [
        ("k1", "gone", EventNotFoundError, None),
        ("k1", "at_a_held_index", EventIndexTakenError, None),
        ("k1", "under_a_held_key", IdempotencyKeyTakenError, "'k5'"),
        ("k2", "gone", EventNotFoundError, None),
        ("k2", "at_a_held_index", EventIndexTakenError, None),
    ],
    ids=[
        "held-key-gone-target",
        "held-key-target-at-a-held-index",
        "held-key-target-under-a-held-key",
        "key-its-target-takes-gone-target",
        "key-its-target-takes-target-at-a-held-index",
    ],
)
async def test_a_change_s_target_is_refused_before_its_key(
    contract_store: ConversationStore,
    change_key: str,
    target_is: str,
    refused: type[Exception],
    named: str | None,
) -> None:
    """RFC §13.4, §14.3: a change's commit refuses its target first, gone
    from the room or rewritten onto what another event holds, then the
    change's own key, held by another event (k1) or the one its commit
    gives its target (k2): every store gives the same error, nothing
    written."""
    store = contract_store
    room = await store.create_room(Room(id=uuid4().hex))
    try:
        for body, key in (("holder", "k1"), ("other", "k5")):
            await store.commit_event(
                room.id, make_event(room_id=room.id, body=body, idempotency_key=key)
            )
        target = await store.commit_event(
            room.id, make_event(room_id=room.id, body="v1", idempotency_key="kt")
        )
        if target_is == "gone":
            # Under a key another event holds: gone is refused first.
            target = make_event(room_id=room.id, body="v1", idempotency_key="k5")
        edit, edited = _edit_of(target, "v2")
        rewrite: dict[str, Any] = {
            "gone": {},
            "at_a_held_index": {"index": 0},
            "under_a_held_key": {"idempotency_key": "k5"},
        }[target_is]
        if change_key == "k2":
            rewrite["idempotency_key"] = "k2"

        with pytest.raises(refused, match=named):
            await store.commit_event(
                room.id,
                edit.model_copy(update={"idempotency_key": change_key}),
                target=edited.model_copy(update=rewrite),
            )

        timeline = await store.list_events(room.id, offset=0, limit=10)
        assert [(e.index, e.idempotency_key, e.content) for e in timeline] == [
            (0, "k1", TextContent(body="holder")),
            (1, "k5", TextContent(body="other")),
            (2, "kt", TextContent(body="v1")),
        ]
    finally:
        await store.delete_room(room.id)


async def test_a_delete_marks_its_target_s_edits_deleted(
    contract_store: ConversationStore,
) -> None:
    """RFC §10.3: an edit holds a version of its target's text, so the
    delete's commit marks it deleted with its target, in one transaction: a
    history that holds the edit and not the message still withholds it."""
    room = await contract_store.create_room(Room(id=uuid4().hex))
    try:
        store = contract_store
        target = await store.commit_event(room.id, make_event(room_id=room.id, body="v1"))
        other = await store.commit_event(room.id, make_event(room_id=room.id, body="other"))
        edit, edited = _edit_of(target, "v2")
        edit = await store.commit_event(room.id, edit, target=edited)
        kept, kept_edited = _edit_of(other, "other, v2")
        kept = await store.commit_event(room.id, kept, target=kept_edited)
        stored = await store.get_event(target.id)
        assert stored is not None

        await store.commit_event(
            room.id,
            _delete_of(target),
            target=stored.model_copy(update={"metadata": {**stored.metadata, "deleted": True}}),
        )

        marked = await store.get_event(edit.id)
        assert marked is not None and marked.metadata.get("deleted") is True
        assert marked.content == edit.content
        untouched = await store.get_event(kept.id)
        assert untouched is not None and "deleted" not in untouched.metadata
    finally:
        await contract_store.delete_room(room.id)


class _DefaultCommit(InMemoryStore):
    """A store that writes a change's target through the ABC's default, as a
    custom store inheriting it does."""

    async def write_change_target(self, room_id: str, target: RoomEvent) -> None:
        await ConversationStore.write_change_target(self, room_id, target)


class _WritesTheRowAsGiven(InMemoryStore):
    """A custom store whose ``update_event`` writes the row as given, and
    records delivery results through the ABC's default."""

    record_delivery_results = ConversationStore.record_delivery_results

    async def update_event(self, event: RoomEvent) -> RoomEvent:
        self._events[event.id] = event.model_copy(deep=True)
        return event


class _KeepsTheResults(InMemoryStore):
    """A custom store whose ``update_event`` keeps the stored results, as the
    contract says, and records them through the ABC's default."""

    record_delivery_results = ConversationStore.record_delivery_results


@pytest.mark.parametrize("store_class", [_WritesTheRowAsGiven, _KeepsTheResults])
async def test_the_default_delivery_record_writes_the_results_or_says_it_cannot(
    store_class: type[InMemoryStore],
) -> None:
    """The ABC's default record writes the results through ``update_event``,
    which a store writing the row as given lets it do; over one keeping the
    stored results it raises, nothing written, rather than record nothing."""
    store = store_class()
    room = await store.create_room(Room(id=uuid4().hex))
    event = await store.commit_event(room.id, make_event(room_id=room.id))
    results = {"sms": {"status": "failed"}}

    if store_class is _KeepsTheResults:
        with pytest.raises(NotImplementedError, match="override record_delivery_results"):
            await store.record_delivery_results(room.id, event.id, results)
        expected: dict[str, Any] = {}
    else:
        await store.record_delivery_results(room.id, event.id, results)
        expected = results

    stored = await store.get_event(event.id)
    assert stored is not None and stored.delivery_results == expected


class _DefaultsOverAnAsGivenRow(_WritesTheRowAsGiven):
    """A custom store on every ABC default, whose ``update_event`` writes the
    row as given."""

    write_change_target = ConversationStore.write_change_target


async def test_the_default_target_write_keeps_the_recorded_results() -> None:
    """RFC §10.3, §14.3: a change's target written through the ABC's
    defaults keeps the delivery results recorded on the row since its copy
    was read, as the shipped stores do, over a store whose ``update_event``
    writes the row as given."""
    store = _DefaultsOverAnAsGivenRow()
    room = await store.create_room(Room(id=uuid4().hex))
    event = await store.commit_event(room.id, make_event(room_id=room.id))
    read_before = await store.get_event(event.id)
    assert read_before is not None
    results = {"sms": {"status": "failed"}}
    await store.record_delivery_results(room.id, event.id, results)
    edit, edited = _edit_of(read_before, "changed")

    await store.write_change_target(room.id, edited)

    after = await store.get_event(event.id)
    assert after is not None
    assert (after.content, after.delivery_results) == (edited.content, results)


async def test_the_default_target_write_marks_a_deleted_target_s_edits() -> None:
    """The ABC's default marks a deleted target's edits, found by their
    content's target as the shipped stores do: a row typed otherwise that
    carries an edit (one stored before step 8a told them apart) is marked
    too."""
    store = _DefaultCommit()
    room = await store.create_room(Room(id=uuid4().hex))
    target = await store.commit_event(room.id, make_event(room_id=room.id, body="v1"))
    edit, edited = _edit_of(target, "v2")
    edit = await store.commit_event(room.id, edit, target=edited)
    untyped = await store.commit_event(
        room.id, edit.model_copy(update={"id": uuid4().hex, "type": EventType.MESSAGE})
    )

    deleted = edited.model_copy(update={"metadata": {**edited.metadata, "deleted": True}})
    await store.write_change_target(room.id, deleted)

    for row in (edit, untyped):
        marked = await store.get_event(row.id)
        assert marked is not None and marked.metadata.get("deleted") is True


async def test_a_change_s_target_is_written_alone_with_its_edits_marked(
    contract_store: ConversationStore,
) -> None:
    """RFC §10.3: a change the persistence policy keeps out of the timeline
    writes its target alone, no row of its own, and a delete marks the
    target's edits deleted with it, in one transaction."""
    room = await contract_store.create_room(Room(id=uuid4().hex))
    try:
        store = contract_store
        target = await store.commit_event(room.id, make_event(room_id=room.id, body="v1"))
        edit, edited = _edit_of(target, "v2")
        edit = await store.commit_event(room.id, edit, target=edited)
        before = await store.get_room(room.id)
        assert before is not None

        await store.write_change_target(room.id, edited.model_copy(update={"metadata": {}}))
        assert "deleted" not in (await store.get_event(edit.id)).metadata  # type: ignore[union-attr]
        deleted = edited.model_copy(update={"metadata": {**edited.metadata, "deleted": True}})
        await store.write_change_target(room.id, deleted)

        assert await store.get_event(target.id) == deleted
        marked = await store.get_event(edit.id)
        assert marked is not None and marked.metadata.get("deleted") is True
        after = await store.get_room(room.id)
        assert after is not None and after.event_count == before.event_count
        assert len(await store.list_events(room.id)) == 2
        with pytest.raises(EventNotFoundError):
            await store.write_change_target(room.id, make_event(room_id=room.id))
    finally:
        await contract_store.delete_room(room.id)


@pytest.mark.parametrize("activity", [True, False])
async def test_a_delivered_commit_resumes_a_paused_room_and_no_other_does(
    contract_store: ConversationStore, activity: bool
) -> None:
    """RFC §5.1, §10.1 step 12: an activity commit moves ``last_activity_at``
    and resumes a PAUSED room, ACTIVE with ``paused_at`` null, in the
    commit's transaction; a commit that is no activity writes neither."""
    paused_at = datetime(2026, 1, 1, 12, tzinfo=UTC)
    room = await contract_store.create_room(
        Room(id=uuid4().hex, status=RoomStatus.PAUSED, paused_at=paused_at)
    )
    assert await contract_store.get_room(room.id) == room

    await contract_store.commit_event(
        room.id, make_event(room_id=room.id, body="hi"), activity=activity
    )

    stored = await contract_store.get_room(room.id)
    assert stored is not None
    if activity:
        assert (stored.status, stored.paused_at) == (RoomStatus.ACTIVE, None)
        assert stored.timers.last_activity_at is not None
    else:
        assert (stored.status, stored.paused_at) == (RoomStatus.PAUSED, paused_at)
        assert stored.timers.last_activity_at is None
    found = await contract_store.find_rooms(status=str(stored.status))
    assert room.id in {r.id for r in found}


async def test_a_room_is_written_if_it_still_holds_what_the_write_was_computed_from(
    contract_store: ConversationStore,
) -> None:
    """RFC §5.1: a timer transition computed from a room read earlier is a
    compare-and-set on the status, ``paused_at`` and ``last_activity_at``
    it read; a commit that resumed the room meanwhile refuses it, nothing
    written."""
    paused_at = datetime(2026, 1, 1, 12, tzinfo=UTC)
    room = await contract_store.create_room(
        Room(id=uuid4().hex, status=RoomStatus.PAUSED, paused_at=paused_at)
    )
    closed = room.model_copy(
        update={"status": RoomStatus.CLOSED, "paused_at": None, "closed_at": paused_at}
    )
    expected = {"status": RoomStatus.PAUSED, "paused_at": paused_at, "last_activity_at": None}

    await contract_store.commit_event(room.id, make_event(room_id=room.id, body="hi"))
    refused = await contract_store.update_room_if(closed, **expected)
    resumed = await contract_store.get_room(room.id)
    assert refused is None
    assert resumed is not None and resumed.status is RoomStatus.ACTIVE

    current = {
        "status": RoomStatus.ACTIVE,
        "paused_at": None,
        "last_activity_at": resumed.timers.last_activity_at,
    }
    written = await contract_store.update_room_if(closed, **current)
    assert written is not None and written.status is RoomStatus.CLOSED
    stored = await contract_store.get_room(room.id)
    assert stored is not None
    assert (stored.status, stored.event_count) == (RoomStatus.CLOSED, 1)


async def test_a_key_is_found_within_its_channel_or_within_the_room(
    contract_store: ConversationStore,
) -> None:
    """RFC §13.4, §14.1: a key is looked up within its room and its source
    channel; with no channel, within the room whatever channel committed
    it, the lowest index first, for a proactive delivery's key (§22.1)."""
    room = await contract_store.create_room(Room(id=uuid4().hex))
    try:
        first = await contract_store.commit_event(
            room.id, make_event(room_id=room.id, channel_id="sms", idempotency_key="k")
        )
        await contract_store.commit_event(
            room.id, make_event(room_id=room.id, channel_id="web", idempotency_key="k")
        )
        web = await contract_store.get_event_by_idempotency_key(room.id, "k", channel_id="web")
        anywhere = await contract_store.get_event_by_idempotency_key(room.id, "k", channel_id=None)

        assert web is not None and web.source.channel_id == "web"
        assert anywhere is not None and anywhere.id == first.id
        assert await contract_store.check_idempotency(room.id, "k", channel_id=None)
        assert not await contract_store.check_idempotency(room.id, "k", channel_id="email")
        assert not await contract_store.check_idempotency(room.id, "other", channel_id=None)
        assert (
            await contract_store.get_event_by_idempotency_key(room.id, "other", channel_id=None)
            is None
        )
    finally:
        await contract_store.delete_room(room.id)


def _refusal_of_a_held_id(store: ConversationStore) -> type[Exception] | None:
    """The database's own error for an event id it holds, which a caller
    catches as such; None for the in-memory store, which has none."""
    if isinstance(store, InMemoryStore):
        return None
    if isinstance(store, SQLiteStore):
        return sqlite3.IntegrityError
    import asyncpg  # optional: only the Postgres run gets here

    return asyncpg.UniqueViolationError


async def test_a_key_its_channel_holds_refuses_another_event(
    contract_store: ConversationStore,
) -> None:
    """RFC §13.4, §14.3: a key is unique per room and per source channel. A
    direct commit of another event under a key its channel holds in the room
    raises ``IdempotencyKeyTakenError``, nothing written, a change's target
    included, and so does its insert through ``add_event`` or
    ``add_event_auto_index``, ``add_event`` at the index the key's holder
    holds too (RMK-2560). A second commit of the event itself is the
    database's refusal of a held id, as it was: a caller catches the
    driver's own error, and so is a second add of a stored event under the
    key and at the index another event holds."""
    room = await contract_store.create_room(Room(id=uuid4().hex))
    try:
        first = await contract_store.commit_event(
            room.id, make_event(room_id=room.id, channel_id="sms", idempotency_key="k")
        )
        target = await contract_store.commit_event(
            room.id, make_event(room_id=room.id, channel_id="sms")
        )
        edit, edited = _edit_of(target, "changed")
        edit = edit.model_copy(update={"source": first.source, "idempotency_key": "k"})

        with pytest.raises(IdempotencyKeyTakenError):
            await contract_store.commit_event(room.id, edit, target=edited)

        assert await contract_store.get_event(edit.id) is None
        kept = await contract_store.get_event(target.id)
        assert kept is not None
        assert (kept.content, kept.metadata) == (target.content, target.metadata)
        inserted = make_event(room_id=room.id, channel_id="sms", idempotency_key="k", index=50)
        with pytest.raises(IdempotencyKeyTakenError):
            await contract_store.add_event(inserted)
        with pytest.raises(IdempotencyKeyTakenError):
            await contract_store.add_event_auto_index(room.id, inserted)
        with pytest.raises(IdempotencyKeyTakenError):
            await contract_store.add_event(inserted.model_copy(update={"index": first.index}))
        assert await contract_store.get_event(inserted.id) is None
        held = await contract_store.get_event_by_idempotency_key(room.id, "k", channel_id="sms")
        assert held is not None and held.id == first.id
        after = await contract_store.get_room(room.id)
        assert after is not None and after.event_count == 2
        refusal = _refusal_of_a_held_id(contract_store)
        if refusal is not None:
            with pytest.raises(refusal):
                await contract_store.commit_event(room.id, first)
            with pytest.raises(refusal):
                await contract_store.add_event(
                    target.model_copy(update={"idempotency_key": "k", "index": first.index})
                )
    finally:
        await contract_store.delete_room(room.id)


async def test_an_event_at_a_held_index_is_refused(contract_store: ConversationStore) -> None:
    """RFC §8.1, §14.3: an index is unique in its room. An event added at an
    index another event holds raises ``EventIndexTakenError``, nothing
    written, the stored one kept and the room's counters unmoved; an index no
    event holds is taken. A second write of the stored event itself is the
    database's refusal of a held id."""
    room = await contract_store.create_room(Room(id=uuid4().hex))
    try:
        first = await contract_store.commit_event(room.id, make_event(room_id=room.id))
        await contract_store.commit_event(room.id, make_event(room_id=room.id))
        before = await contract_store.get_room(room.id)
        again = make_event(room_id=room.id, body="again", index=first.index)

        with pytest.raises(EventIndexTakenError):
            await contract_store.add_event(again)

        assert await contract_store.get_event(again.id) is None
        kept = await contract_store.get_event(first.id)
        assert kept is not None and kept.content == first.content
        after = await contract_store.get_room(room.id)
        assert before is not None and after is not None
        assert (after.event_count, after.latest_index) == (before.event_count, before.latest_index)
        free = await contract_store.add_event(make_event(room_id=room.id, index=5))
        assert free.index == 5
        refusal = _refusal_of_a_held_id(contract_store)
        if refusal is not None:
            with pytest.raises(refusal):
                await contract_store.add_event(first)
    finally:
        await contract_store.delete_room(room.id)


class _Point(BaseModel):
    x: float


class _Stamped(BaseModel):
    at: datetime


@dataclass
class _Built:
    """A dataclass whose construction takes what it does not keep, and
    records each time it runs."""

    at: datetime
    seed: InitVar[int]
    runs: list[int] = field(default_factory=list)

    def __post_init__(self, seed: int) -> None:
        self.runs.append(seed)


@dataclass
class _Box:
    size: float


class _Shade(StrEnum):
    RED = "red"


class _Count(IntEnum):
    THREE = 3


class _Color(Enum):
    RED = "red"


class _Secret:
    """A value JSON has no form for, whose text no refusal shows."""

    def __repr__(self) -> str:
        return "s3cr3t"


# A member an assignment after construction set to a type it does not
# take: where it sits, its name, the value, and the store's refusal. The
# channel data itself is refused when it is no ChannelData, even a dict
# whose members are well typed, which the stores read three ways.
_MISTYPED: dict[str, tuple[str, str, object, str]] = {
    "thread_id": (
        "channel_data",
        "thread_id",
        5,
        "channel data's key \"thread_id\" is its member's, which takes a text or null,"
        " not a number",
    ),
    "provider": (
        "channel_data",
        "provider",
        {"token": "s3cr3t"},
        "channel data's key \"provider\" is its member's, which takes a text or null,"
        " not an object",
    ),
    "extra": (
        "channel_data",
        "extra",
        "x",
        "channel data's key \"extra\" is its member's, which takes an object, not a text",
    ),
    "metadata": ("event", "metadata", "x", "an event's metadata takes an object, not a text"),
    "participant_id": (
        "source",
        "participant_id",
        5,
        "an event source's participant_id takes a text or null, not a number",
    ),
    "channel_data": (
        "event",
        "channel_data",
        {"thread_id": "t1"},
        "an event's channel_data takes a ChannelData, not a value of type dict",
    ),
    "no channel_data": (
        "event",
        "channel_data",
        None,
        "an event's channel_data takes a ChannelData, not null",
    ),
    "thread_id bytes": (
        "channel_data",
        "thread_id",
        b"t1",
        "channel data's key \"thread_id\" is its member's, which takes a text or null,"
        " not a value of type bytes",
    ),
    # A member that takes a model holding anything else (RMK-2530): a
    # strict read of its dump would take a dict for that model.
    "content as a dict": (
        "event",
        "content",
        {"type": "text", "body": "s3cr3t"},
        "an event's content takes a content, not a value of type dict",
    ),
    "source as a dict": (
        "event",
        "source",
        {"channel_id": "s3cr3t", "channel_type": "sms"},
        "an event's source takes an EventSource, not a value of type dict",
    ),
    "a composite's part as a dict": (
        "event",
        "content",
        CompositeContent.model_construct(
            parts=[TextContent(body="a"), {"type": "text", "body": "s3cr3t"}]
        ),
        "an event's member content.parts.1 takes a content, not a value of type dict",
    ),
    "an edit's new content as a dict": (
        "event",
        "content",
        EditContent.model_construct(
            target_event_id="e1", new_content={"type": "text", "body": "s3cr3t"}
        ),
        "an event's member content.new_content takes a content, not a value of type dict",
    ),
    # A member that takes any value holding another container than it takes:
    # its contents take anything, its container does not (RMK-2530).
    "raw_payload as a text": (
        "source",
        "raw_payload",
        "s3cr3t",
        "an event source's raw_payload takes an object, not a text",
    ),
    "delivery_results as an array": (
        "event",
        "delivery_results",
        ["s3cr3t"],
        "an event's delivery_results takes an object, not an array",
    ),
    "tool arguments as a text": (
        "event",
        "content",
        ToolCallContent.model_construct(tool_name="t", tool_id="c1", arguments="s3cr3t"),
        "an event's member content.arguments takes an object, not a text",
    ),
    "structured content as an array": (
        "event",
        "content",
        ToolCallContent.model_construct(
            tool_name="t", tool_id="c1", structured_content=["s3cr3t"]
        ),
        "an event's member content.structured_content takes an object or null, not an array",
    ),
    "system data as a text": (
        "event",
        "content",
        SystemContent.model_construct(body="x", data="s3cr3t"),
        "an event's member content.data takes an object, not a text",
    ),
    "buttons as an object": (
        "event",
        "content",
        RichContent.model_construct(body="x", buttons={"token": "s3cr3t"}),
        "an event's member content.buttons takes an array of objects, not an object",
    ),
    "a button as a text": (
        "event",
        "content",
        RichContent.model_construct(body="x", buttons=["s3cr3t"]),
        "an event's member content.buttons.0 takes an object, not a text",
    ),
    "cards as a text": (
        "event",
        "content",
        RichContent.model_construct(body="x", cards="s3cr3t"),
        "an event's member content.cards takes an array of objects, not a text",
    ),
    "a composite part's arguments as a text": (
        "event",
        "content",
        CompositeContent.model_construct(
            parts=[
                TextContent(body="a"),
                ToolCallContent.model_construct(tool_name="t", tool_id="c1", arguments="s3cr3t"),
            ]
        ),
        "an event's member content.parts.1.arguments takes an object, not a text",
    ),
    # Any other typed member of an event, by its path (RMK-2530).
    "source.channel_id": (
        "source",
        "channel_id",
        {"token": "s3cr3t"},
        "an event's member source.channel_id is refused: Input should be a valid string,"
        " not an object",
    ),
    "source.external_id": (
        "source",
        "external_id",
        {"token": "s3cr3t"},
        "an event's member source.external_id is refused: Input should be a valid string,"
        " not an object",
    ),
    "source.provider": (
        "source",
        "provider",
        ["s3cr3t"],
        "an event's member source.provider is refused: Input should be a valid string,"
        " not an array",
    ),
    "idempotency_key": (
        "event",
        "idempotency_key",
        {"token": "s3cr3t"},
        "an event's member idempotency_key is refused: Input should be a valid string,"
        " not an object",
    ),
    "correlation_id": (
        "event",
        "correlation_id",
        ["s3cr3t"],
        "an event's member correlation_id is refused: Input should be a valid string,"
        " not an array",
    ),
    "blocked_by": (
        "event",
        "blocked_by",
        5,
        "an event's member blocked_by is refused: Input should be a valid string, not a number",
    ),
    "visibility": (
        "event",
        "visibility",
        {"token": "s3cr3t"},
        "an event's member visibility is refused: Input should be a valid string, not an object",
    ),
    "status": (
        "event",
        "status",
        "s3cr3t",
        "an event's member status is refused: Input should be an instance of EventStatus,"
        " not a text",
    ),
    "chain_depth": (
        "event",
        "chain_depth",
        "7",
        "an event's member chain_depth is refused: Input should be a valid integer, not a text",
    ),
    "content.body": (
        "content",
        "body",
        {"token": "s3cr3t"},
        "an event's member content.body is refused: Input should be a valid string, not an object",
    ),
    # A value with no JSON form nested in metadata or extra (RFC §1.4).
    "metadata's object": (
        "event",
        "metadata",
        {"token": [_Secret()]},
        "an event's metadata holds a value of type _Secret, which has no JSON form",
    ),
    "extra's object": (
        "channel_data",
        "extra",
        {"raw": {"token": _Secret()}},
        'channel data\'s key "extra" holds a value of type _Secret, which has no JSON form',
    ),
    "metadata's NaN": (
        "event",
        "metadata",
        {"score": math.nan},
        "an event's metadata holds a non-finite number, which has no JSON form",
    ),
    "extra's infinity": (
        "channel_data",
        "extra",
        {"score": -math.inf},
        'channel data\'s key "extra" holds a non-finite number, which has no JSON form',
    ),
    "metadata's NaN in a model": (
        "event",
        "metadata",
        {"point": _Point(x=math.nan)},
        "an event's metadata holds a non-finite number, which has no JSON form",
    ),
    "extra's infinity in a dataclass": (
        "channel_data",
        "extra",
        {"box": [_Box(size=math.inf)]},
        'channel data\'s key "extra" holds a non-finite number, which has no JSON form',
    ),
    "metadata's colliding key": (
        "event",
        "metadata",
        {"inner": {1: "int", "1": "text"}},
        "an event's metadata holds a key of type int that is another key in JSON,"
        " which has no JSON form",
    ),
    # Bytes are written as their UTF-8 text, and those that are no UTF-8
    # refused; an instant as a key is written in UTC, which one with no
    # offset can share with another (HITL 511eeb91, C). The bytes escaped
    # as a UnicodeDecodeError, whose words held one of them.
    "metadata's bytes that are no UTF-8": (
        "event",
        "metadata",
        {"blob": b"\xffs3cr3t"},
        "an event's metadata holds a value of type bytes, which has no JSON form",
    ),
    "extra's instants as one key": (
        "channel_data",
        "extra",
        {datetime(2026, 1, 2, 3, 4, 5): "a", datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC): "b"},
        'channel data\'s key "extra" holds a key of type datetime that is another key in JSON,'
        " which has no JSON form",
    ),
    # An instant whose UTC falls outside the years 1 to 9999 has no form:
    # an OverflowError escaped.
    "metadata's instant past UTC's years": (
        "event",
        "metadata",
        {"at": datetime.min.replace(tzinfo=timezone(timedelta(hours=2)))},
        "an event's metadata holds a value of type datetime, which has no JSON form",
    ),
    # The event's other members that take any value (RMK-2543).
    "raw_payload's object": (
        "source",
        "raw_payload",
        {"token": _Secret()},
        "an event source's raw_payload holds a value of type _Secret, which has no JSON form",
    ),
    "delivery_results' object": (
        "event",
        "delivery_results",
        {"sms": {"token": _Secret()}},
        "an event's delivery_results holds a value of type _Secret, which has no JSON form",
    ),
    "tool arguments' NaN": (
        "event",
        "content",
        ToolCallContent(tool_name="t", tool_id="c1", arguments={"score": math.nan}),
        "a tool call's arguments holds a non-finite number, which has no JSON form",
    ),
    "tool result's object": (
        "event",
        "content",
        ToolCallContent(tool_name="t", tool_id="c1", result=[{"token": _Secret()}]),
        "a tool call's result holds a value of type _Secret, which has no JSON form",
    ),
    "structured content's colliding key": (
        "event",
        "content",
        ToolCallContent(
            tool_name="t", tool_id="c1", structured_content={"inner": {1: "a", "1": "b"}}
        ),
        "a tool call's structured_content holds a key of type int that is another key in JSON,"
        " which has no JSON form",
    ),
    "system data's object": (
        "event",
        "content",
        SystemContent(body="x", data={"token": _Secret()}),
        "a system content's data holds a value of type _Secret, which has no JSON form",
    ),
    "button's infinity": (
        "event",
        "content",
        RichContent(body="x", buttons=[{"weight": math.inf}]),
        "a rich content's buttons holds a non-finite number, which has no JSON form",
    ),
    "card's object": (
        "event",
        "content",
        RichContent(body="x", cards=[{"token": _Secret()}]),
        "a rich content's cards holds a value of type _Secret, which has no JSON form",
    ),
    "composite part's object": (
        "event",
        "content",
        CompositeContent(
            parts=[TextContent(body="a"), SystemContent(body="b", data={"t": _Secret()})]
        ),
        "a system content's data holds a value of type _Secret, which has no JSON form",
    ),
}


def _mistyped(event: RoomEvent, mistype: str) -> RoomEvent:
    """*event* with the member *mistype* names set past its model's check."""
    where, name, value, _ = _MISTYPED[mistype]
    owners = {
        "event": event,
        "source": event.source,
        "channel_data": event.channel_data,
        "content": event.content,
    }
    owner = owners[where]
    setattr(owner, name, value)
    return event


@pytest.mark.parametrize("mistype", list(_MISTYPED))
async def test_a_member_holding_a_type_it_does_not_take_is_never_written(
    contract_store: ConversationStore, mistype: str
) -> None:
    """RFC §5.4, §14.3: a value an assignment after construction put in a
    member that does not take it (no stored model checks an assignment) is
    refused by each write of an event: an add, an add at the next index, a
    commit, a commit's target, an update and a change's target written
    alone. So is a value with no faithful JSON form nested in metadata or
    channel data's ``extra`` (§1.4): an object, NaN or an infinity at any
    depth, a model's or a dataclass's field included, a key another key's
    JSON form repeats. The three stores kept it, wrote it as null, kept one
    of the keys or refused it with the value in their words. So is any other
    typed member set past its check (RMK-2530): the in-memory store kept it,
    SQLite and Postgres wrote it or failed, a serializer's warning showing
    the value. Each raises ``ValueError`` naming the member, what it takes
    and the JSON type it got, never the value, and no warning writes it;
    nothing is written and no index taken. The words of a channel data's
    member are roomkit-rs's."""
    refusal = _MISTYPED[mistype][3]
    room = await contract_store.create_room(Room(id=uuid4().hex))
    try:
        kept = await contract_store.commit_event(room.id, make_event(room_id=room.id))
        edit, _ = _edit_of(kept, "changed")

        def fresh(**fields: Any) -> RoomEvent:
            return _mistyped(make_event(room_id=room.id, **fields), mistype)

        def changed() -> RoomEvent:
            return _mistyped(kept.model_copy(deep=True), mistype)

        writes = {
            "add_event": lambda: contract_store.add_event(fresh(index=7)),
            "add_event_auto_index": lambda: contract_store.add_event_auto_index(room.id, fresh()),
            "commit_event": lambda: contract_store.commit_event(room.id, fresh()),
            "commit_event's target": lambda: contract_store.commit_event(
                room.id, edit, target=changed()
            ),
            "update_event": lambda: contract_store.update_event(changed()),
            "write_change_target": lambda: contract_store.write_change_target(room.id, changed()),
        }
        outcomes: dict[str, str] = {}
        with warnings.catch_warnings(record=True) as warned:
            warnings.simplefilter("always")
            for door, write in writes.items():
                try:
                    await write()
                    outcomes[door] = "written"
                except Exception as error:
                    outcomes[door] = f"{type(error).__name__}: {error}"
        assert outcomes == dict.fromkeys(writes, f"ValueError: {refusal}")
        # Nor does a serializer's warning write the value.
        assert [str(warning.message) for warning in warned] == []

        stored = await contract_store.list_events(room.id)
        assert [event.id for event in stored] == [kept.id]
        assert stored[0].model_dump() == kept.model_dump()
        after = await contract_store.add_event_auto_index(room.id, make_event(room_id=room.id))
        assert after.index == 1
    finally:
        await contract_store.delete_room(room.id)


# What no store keeps in a text (RFC §14.3, HITL ba05cb9d): U+0000, which
# Postgres keeps in no text column and no JSON document, and a lone
# surrogate, which has no UTF-8 form, by the words naming each.
_UNKEPT = {
    "nul": ("\x00", "the character U+0000"),
    "lone surrogate": ("\ud800", "a lone surrogate"),
}


def _holding(event: RoomEvent, case: str, char: str) -> RoomEvent:
    """*event* holding *char* where *case* puts it: in a text of one of its
    members, or in a key of one of its maps."""
    source = event.source
    changes: dict[str, dict[str, Any]] = {
        "content's body": {"content": TextContent(body=f"a{char}b")},
        "tool call's arguments": {
            "content": ToolCallContent(tool_id="t", tool_name="n", arguments={"q": [char]})
        },
        "metadata's value": {"metadata": {"note": f"x{char}"}},
        "metadata's key": {"metadata": {f"k{char}": 1}},
        "raw_payload": {"source": source.model_copy(update={"raw_payload": {"x": char}})},
        "channel_id": {"source": source.model_copy(update={"channel_id": f"sms{char}"})},
        "channel data's extra": {"channel_data": ChannelData(extra={"e": char})},
        "channel data's own key": {"channel_data": ChannelData.model_validate({"note": char})},
        "idempotency_key": {"idempotency_key": f"k{char}"},
        # Values a store writes as a text: bytes as their UTF-8 text, an
        # enum member as its value.
        "raw_payload's bytes": {
            "source": source.model_copy(update={"raw_payload": {"x": _as_bytes(f"a{char}")}})
        },
        "extra's enum member": {"channel_data": ChannelData(extra={"e": _enum_holding(char)})},
    }
    return event.model_copy(update=changes[case])


def _as_bytes(text: str) -> bytes:
    """*text*'s UTF-8 bytes; a lone surrogate's, which no case reads, kept
    as they come."""
    return text.encode("utf-8", "surrogatepass")


def _enum_holding(char: str) -> Enum:
    """An enum member whose value is a text holding *char*: its JSON form."""
    return Enum("Held", {"VALUE": f"x{char}"}).VALUE


# The member each case puts the character in, as a refusal names it.
_UNKEPT_MEMBERS = {
    "content's body": "content",
    "tool call's arguments": "content",
    "metadata's value": "metadata",
    "metadata's key": "metadata",
    "raw_payload": "source",
    "channel_id": "source",
    "channel data's extra": "channel_data",
    "channel data's own key": "channel_data",
    "idempotency_key": "idempotency_key",
    "raw_payload's bytes": "source",
    "extra's enum member": "channel_data",
}


def _unkept_cases(cases: list[str]) -> list[Any]:
    """Each of *cases* with each character, but bytes holding a lone
    surrogate, which has no UTF-8 form."""
    return [
        pytest.param(case, unkept, id=f"{case}-{unkept}")
        for case in cases
        for unkept in _UNKEPT
        if not ("bytes" in case and unkept == "lone surrogate")
    ]


@pytest.mark.parametrize(("case", "unkept"), _unkept_cases(list(_UNKEPT_MEMBERS)))
async def test_a_text_a_store_cannot_keep_is_never_written(
    contract_store: ConversationStore, case: str, unkept: str
) -> None:
    """RFC §14.3, HITL ba05cb9d: an event holding U+0000 or a lone surrogate
    in any of its texts, a key of one of its maps included, is refused by
    each write of an event: an add, an add at the next index, a commit, a
    commit's target, an update and a change's target written alone. So is
    one a store writes as a text, bytes or an enum member, which their JSON
    form holds.
    Postgres keeps neither, and refused them in its driver's words; the
    in-memory store and SQLite kept a U+0000 and kept or failed on a lone
    surrogate, some of their words showing it (RMK-2543). Each store raises
    ``ValueError`` naming the event's member and the character, never the
    value; nothing is written and no index taken."""
    char, what = _UNKEPT[unkept]
    refusal = f"an event's {_UNKEPT_MEMBERS[case]} holds {what}, which a store cannot keep"
    room = await contract_store.create_room(Room(id=uuid4().hex))
    try:
        kept = await contract_store.commit_event(room.id, make_event(room_id=room.id))
        edit, _ = _edit_of(kept, "changed")

        def fresh(**fields: Any) -> RoomEvent:
            return _holding(make_event(room_id=room.id, **fields), case, char)

        def changed() -> RoomEvent:
            return _holding(kept, case, char)

        writes = {
            "add_event": lambda: contract_store.add_event(fresh(index=7)),
            "add_event_auto_index": lambda: contract_store.add_event_auto_index(room.id, fresh()),
            "commit_event": lambda: contract_store.commit_event(room.id, fresh()),
            "commit_event's target": lambda: contract_store.commit_event(
                room.id, edit, target=changed()
            ),
            "update_event": lambda: contract_store.update_event(changed()),
            "write_change_target": lambda: contract_store.write_change_target(room.id, changed()),
        }
        outcomes: dict[str, str] = {}
        for door, write in writes.items():
            try:
                await write()
                outcomes[door] = "written"
            except Exception as error:
                outcomes[door] = f"{type(error).__name__}: {error}"
        assert outcomes == dict.fromkeys(writes, f"ValueError: {refusal}")

        stored = await contract_store.list_events(room.id)
        assert [event.id for event in stored] == [kept.id]
        assert stored[0].model_dump() == kept.model_dump()
        after = await contract_store.add_event_auto_index(room.id, make_event(room_id=room.id))
        assert after.index == 1
    finally:
        await contract_store.delete_room(room.id)


@pytest.mark.parametrize(("where", "unkept"), _unkept_cases(["value", "key", "bytes", "enum"]))
async def test_a_delivery_record_holding_a_text_a_store_cannot_keep_is_never_written(
    contract_store: ConversationStore, where: str, unkept: str
) -> None:
    """RFC §10.3, §14.3, HITL ba05cb9d: delivery results holding U+0000 or
    a lone surrogate in a text or a key, or in bytes or an enum member
    their JSON form writes as a text, are refused by
    ``record_delivery_results`` as an event holding one is, by every store,
    nothing written: the event keeps the results it had."""
    char, what = _UNKEPT[unkept]
    room = await contract_store.create_room(Room(id=uuid4().hex))
    try:
        kept = await contract_store.commit_event(room.id, make_event(room_id=room.id))
        await contract_store.record_delivery_results(room.id, kept.id, {"sms": {"ok": True}})
        refused = {
            "value": {"sms": {"error": f"down{char}"}},
            "key": {f"sms{char}": {}},
            "bytes": {"sms": {"error": _as_bytes(f"down{char}")}},
            "enum": {"sms": {"error": _enum_holding(char)}},
        }[where]

        with pytest.raises(ValueError) as raised:
            await contract_store.record_delivery_results(room.id, kept.id, refused)

        assert str(raised.value) == (
            f"an event's delivery_results holds {what}, which a store cannot keep"
        )
        stored = await contract_store.get_event(kept.id)
        assert stored is not None and stored.delivery_results == {"sms": {"ok": True}}
    finally:
        await contract_store.delete_room(room.id)


# A value with a JSON form nested in metadata or extra, and that form (RFC
# §1.4): each store writes it so, as SQLite did (HITL 5d0631e8, B).
_JSON_FORMS: dict[str, tuple[object, object]] = {
    "datetime": (datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC), "2026-01-02T03:04:05Z"),
    # An instant is written in UTC, one with no offset read as UTC (HITL
    # 511eeb91, C): the form kept its offset, and wrote none for the latter.
    "datetime with an offset": (
        datetime(2026, 1, 2, 5, 4, 5, tzinfo=timezone(timedelta(hours=2))),
        "2026-01-02T03:04:05Z",
    ),
    "datetime without an offset": (datetime(2026, 1, 2, 3, 4, 5), "2026-01-02T03:04:05Z"),
    "a dataclass's datetime": (
        _Built(at=datetime(2026, 1, 2, 5, 4, 5, tzinfo=timezone(timedelta(hours=2))), seed=1),
        {"at": "2026-01-02T03:04:05Z", "runs": [1]},
    ),
    "a model's datetime": (
        _Stamped(at=datetime(2026, 1, 2, 5, 4, 5, tzinfo=timezone(timedelta(hours=2)))),
        {"at": "2026-01-02T03:04:05Z"},
    ),
    "uuid": (UUID(int=7), "00000000-0000-0000-0000-000000000007"),
    "decimal": (Decimal("1.5"), "1.5"),
    "set": ({"x"}, ["x"]),
    "tuple": (("a", 1), ["a", 1]),
    "bytes": (b"raw", "raw"),
    # Bytes are their UTF-8 text, not base64 (HITL 511eeb91, C).
    "bytes past ASCII": ("café".encode(), "café"),
    "enum": (_Color.RED, "red"),
    "text enum": (_Shade.RED, "red"),
    "integer enum": (_Count.THREE, 3),
    "integer key": ({1: "x"}, {"1": "x"}),
    "nested": ({"a": {2: [("b",)]}}, {"a": {"2": [["b"]]}}),
}


@pytest.mark.parametrize("kind", list(_JSON_FORMS))
async def test_a_value_with_a_json_form_is_written_in_it(
    contract_store: ConversationStore, kind: str
) -> None:
    """RFC §1.4: a value nested in an event's metadata or its channel
    data's ``extra`` that is no JSON value but has a JSON form (a datetime,
    a set, an enum member, an integer key) is written in that form by each
    write of an event of the three stores, so that each hands the same back,
    from the write and from a read. The in-memory store kept the object,
    and Postgres refused it in metadata, its error carrying the value."""
    value, written = _JSON_FORMS[kind]
    room = await contract_store.create_room(Room(id=uuid4().hex))
    try:
        kept = await contract_store.commit_event(room.id, make_event(room_id=room.id))
        edit, _ = _edit_of(kept, "changed")

        def holding(event: RoomEvent) -> RoomEvent:
            event.metadata = {"v": value}
            event.channel_data.extra = {"v": value}
            return event

        def fresh(**fields: Any) -> RoomEvent:
            return holding(make_event(room_id=room.id, **fields))

        def changed() -> RoomEvent:
            return holding(kept.model_copy(deep=True))

        writes = {
            "add_event": lambda: contract_store.add_event(fresh(index=7)),
            "add_event_auto_index": lambda: contract_store.add_event_auto_index(room.id, fresh()),
            "commit_event": lambda: contract_store.commit_event(room.id, fresh()),
            "commit_event's target": lambda: contract_store.commit_event(
                room.id, edit, target=changed()
            ),
            "update_event": lambda: contract_store.update_event(changed()),
            "write_change_target": lambda: contract_store.write_change_target(room.id, changed()),
        }
        # What the write returns, when it returns the event written, and
        # what a read then gives of metadata, and of extra where the three
        # stores write channel data: Postgres's rewrite keeps the stored
        # one (RMK-2540).
        targets = {"commit_event's target", "write_change_target"}
        rewrites = {*targets, "update_event"}
        found: dict[str, list[object]] = {}
        for door, write in writes.items():
            returned = await write()
            read = await contract_store.get_event(kept.id if door in targets else returned.id)
            assert read is not None
            found[door] = [read.metadata["v"]]
            if door not in targets:
                found[door].append(returned.metadata["v"])
            if door not in rewrites:
                found[door] += [read.channel_data.extra["v"], returned.channel_data.extra["v"]]
        # By their repr: an enum member equals its value, and is no JSON value.
        assert {door: repr(values) for door, values in found.items()} == {
            door: repr([written] * (1 + (door not in targets) + 2 * (door not in rewrites)))
            for door in writes
        }
    finally:
        await contract_store.delete_room(room.id)


def _in_content(content: Any) -> Any:
    """A setter that puts its value where *content*, a function of it,
    holds it, as the event's content."""

    def put(event: RoomEvent, value: Any) -> None:
        event.content = content(value)

    return put


def _in_source(event: RoomEvent, value: Any) -> None:
    event.source.raw_payload = value


def _in_results(event: RoomEvent, value: Any) -> None:
    event.delivery_results = {"sms": value}


# Each member of an event, past metadata and extra, that takes any value
# (RMK-2543): how a value is put there, and read back.
_FREE: dict[str, tuple[Any, Any]] = {
    "raw_payload": (_in_source, lambda e: e.source.raw_payload),
    "delivery_results": (_in_results, lambda e: e.delivery_results["sms"]),
    "tool arguments": (
        _in_content(lambda v: ToolCallContent(tool_name="t", tool_id="c1", arguments=v)),
        lambda e: e.content.arguments,
    ),
    "tool result": (
        _in_content(lambda v: ToolCallContent(tool_name="t", tool_id="c1", result=v)),
        lambda e: e.content.result,
    ),
    "structured content": (
        _in_content(lambda v: ToolCallContent(tool_name="t", tool_id="c1", structured_content=v)),
        lambda e: e.content.structured_content,
    ),
    "system data": (
        _in_content(lambda v: SystemContent(body="x", data=v)),
        lambda e: e.content.data,
    ),
    "buttons": (
        _in_content(lambda v: RichContent(body="x", buttons=[v])),
        lambda e: e.content.buttons[0],
    ),
    "cards": (
        _in_content(lambda v: RichContent(body="x", cards=[v])),
        lambda e: e.content.cards[0],
    ),
    "composite part": (
        _in_content(
            lambda v: CompositeContent(
                parts=[TextContent(body="a"), SystemContent(body="b", data=v)]
            )
        ),
        lambda e: e.content.parts[1].data,
    ),
    "edit's new content": (
        _in_content(
            lambda v: EditContent(
                target_event_id="elsewhere", new_content=SystemContent(body="b", data=v)
            )
        ),
        lambda e: e.content.new_content.data,
    ),
}


@pytest.mark.parametrize("member", list(_FREE))
async def test_each_member_that_takes_any_value_is_written_in_its_json_form(
    contract_store: ConversationStore, member: str
) -> None:
    """RFC §1.4: every member of an event that takes any value (its
    source's raw payload, its delivery results, a tool call's arguments,
    result and structured content, a system content's data, a rich
    content's buttons and cards, in a composite's part or an edit's new
    content too) is written in its JSON form by each store, so that what
    the write returns and what a read gives are the same from each, an
    instant in UTC (HITL 511eeb91, C). The in-memory store kept the
    objects, SQLite returned them, and Postgres refused a raw payload's or
    delivery results' with the value in its error."""
    put, read_back = _FREE[member]
    at = datetime(2026, 1, 2, 5, 4, 5, tzinfo=timezone(timedelta(hours=2)))
    value = {"at": at, "of": {1: ("a", _Shade.RED)}}
    written = {"at": "2026-01-02T03:04:05Z", "of": {"1": ["a", "red"]}}
    room = await contract_store.create_room(Room(id=uuid4().hex))
    try:
        kept = await contract_store.commit_event(room.id, make_event(room_id=room.id))

        def holding(event: RoomEvent) -> RoomEvent:
            put(event, value)
            return event

        writes = {
            "add_event": lambda: contract_store.add_event(
                holding(make_event(room_id=room.id, index=7))
            ),
            "add_event_auto_index": lambda: contract_store.add_event_auto_index(
                room.id, holding(make_event(room_id=room.id))
            ),
            "commit_event": lambda: contract_store.commit_event(
                room.id, holding(make_event(room_id=room.id))
            ),
        }
        if member != "delivery_results":  # a rewrite keeps the stored results
            writes["update_event"] = lambda: contract_store.update_event(
                holding(kept.model_copy(deep=True))
            )
        found = {}
        for door, write in writes.items():
            returned = await write()
            read = await contract_store.get_event(returned.id)
            assert read is not None
            found[door] = repr([read_back(returned), read_back(read)])
        assert found == dict.fromkeys(writes, repr([written, written]))
    finally:
        await contract_store.delete_room(room.id)


@pytest.fixture
def local_time_not_utc(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The machine's local time five hours behind UTC, as a runner's may be:
    a driver that reads an instant with no offset as local time then moves
    it."""
    monkeypatch.setenv("TZ", "EST5")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


_AT = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)

# An instant set on a record past its check (an assignment, a model_copy),
# which the check would have put in UTC.
_PAST_THE_CHECK = {
    "with an offset": _AT.astimezone(timezone(timedelta(hours=2))),
    "without an offset": _AT.replace(tzinfo=None),
}

_Instants = list[datetime | None]


async def _event_instants(store: ConversationStore, room: Room, at: datetime) -> _Instants:
    found: _Instants = []
    fresh = make_event(room_id=room.id)
    fresh.created_at = at
    committed = await store.commit_event(room.id, fresh)
    changed = committed.model_copy(update={"created_at": at})
    updated = await store.update_event(changed)
    for written in (committed, updated):
        read = await store.get_event(written.id)
        found += [written.created_at, read.created_at if read else None]
    return found


async def _room_instants(store: ConversationStore, room: Room, at: datetime) -> _Instants:
    fresh = Room(id=uuid4().hex)
    fresh.created_at = at
    fresh.timers.last_activity_at = at
    created = await store.create_room(fresh)
    read = await store.get_room(created.id)
    found: _Instants = [created.created_at, created.timers.last_activity_at]
    found += [read.created_at, read.timers.last_activity_at] if read else [None, None]
    updated = await store.update_room(room.model_copy(update={"updated_at": at}))
    read = await store.get_room(room.id)
    await store.delete_room(created.id)
    return [*found, updated.updated_at, read.updated_at if read else None]


async def _participant_instants(store: ConversationStore, room: Room, at: datetime) -> _Instants:
    fresh = Participant(id="p", room_id=room.id, channel_id="sms")
    fresh.joined_at = at
    added = await store.add_participant(fresh)
    read = await store.get_participant(room.id, "p")
    found: _Instants = [added.joined_at, read.joined_at if read else None]
    updated = await store.update_participant(added.model_copy(update={"resolved_at": at}))
    read = await store.get_participant(room.id, "p")
    return [*found, updated.resolved_at, read.resolved_at if read else None]


async def _binding_instants(store: ConversationStore, room: Room, at: datetime) -> _Instants:
    fresh = ChannelBinding(room_id=room.id, channel_id="sms", channel_type=ChannelType.SMS)
    fresh.attached_at = at
    found: _Instants = []
    for write in (store.add_binding, store.update_binding):
        written = await write(fresh)
        read = await store.get_binding(room.id, "sms")
        found += [written.attached_at, read.attached_at if read else None]
    return found


async def _task_instants(store: ConversationStore, room: Room, at: datetime) -> _Instants:
    fresh = Task(id=uuid4().hex, room_id=room.id, title="t")
    fresh.created_at = at
    found: _Instants = []
    for write in (store.add_task, store.update_task):
        written = await write(fresh)
        read = await store.get_task(fresh.id)
        found += [written.created_at, read.created_at if read else None]
    observation = Observation(id=uuid4().hex, room_id=room.id, channel_id="ai", content="o")
    observation.created_at = at
    added = await store.add_observation(observation)
    read_observations = await store.list_observations(room.id)
    return [*found, added.created_at, *(o.created_at for o in read_observations)]


async def _voice_delivery_instants(
    store: ConversationStore, room: Room, at: datetime
) -> _Instants:
    fresh = VoiceDeliveryRecord(
        room_id=room.id, channel_id="voice", session_id="s", idempotency_key="k", content_hash="h"
    )
    fresh.created_at = at
    claimed = await store.claim_voice_delivery(fresh)
    read = await store.get_voice_delivery(room.id, fresh.key_hash)
    return [claimed.created_at, read.created_at if read else None]


async def _verification_instants(store: ConversationStore, room: Room, at: datetime) -> _Instants:
    verification = Verification(identity_id="who")
    verification.verified_at = at
    verification.expires_at = at
    put = await store.put_verification(verification)
    read = await store.get_verification("who")
    found: _Instants = [put.verified_at, put.expires_at]
    found += [read.verified_at, read.expires_at] if read else [None, None]
    request = VerificationRequest(
        id=uuid4().hex,
        identity_id="who",
        room_id=room.id,
        channel_id="sms",
        method="code",
        secret_hash="x",
        window_start=_AT,
        created_at=_AT,
        expires_at=_AT,
        max_attempts=3,
    )
    request.window_start = request.created_at = request.expires_at = at
    for write in (store.create_verification_request, store.update_verification_request):
        written = await write(request)
        read_request = await store.get_verification_request(request.id)
        found += [written.window_start, written.created_at, written.expires_at]
        if read_request is not None:
            found += [read_request.window_start, read_request.created_at, read_request.expires_at]
    return found


# Each record with a typed instant, written through each of its store
# writes: the instants the writes return, then those a read gives.
_RECORDS = {
    "event": _event_instants,
    "room": _room_instants,
    "participant": _participant_instants,
    "binding": _binding_instants,
    "task and observation": _task_instants,
    "voice delivery": _voice_delivery_instants,
    "verification": _verification_instants,
}


@pytest.mark.usefixtures("local_time_not_utc")
@pytest.mark.parametrize("given", list(_PAST_THE_CHECK))
@pytest.mark.parametrize("record", list(_RECORDS))
async def test_an_instant_set_past_its_record_s_check_is_written_in_utc(
    contract_store: ConversationStore, record: str, given: str
) -> None:
    """RFC §1.4: a record's typed instant is written in UTC by each store,
    one with no offset read as UTC (HITL 511eeb91, C), whatever set it: an
    assignment or a model_copy skips the model's check, which puts it in
    UTC. Each write returned it as given; the in-memory store kept it so,
    SQLite wrote it so, and Postgres read one with no offset as the
    machine's local time, five hours off here."""
    room = await contract_store.create_room(Room(id=uuid4().hex))
    try:
        found = await _RECORDS[record](contract_store, room, _PAST_THE_CHECK[given])
    finally:
        await contract_store.delete_room(room.id)

    assert found
    assert [value.isoformat() if value else None for value in found] == [_AT.isoformat()] * len(
        found
    )


_Metadata = dict[str, Any]


async def _room_metadata(store: ConversationStore, room: Room, value: object) -> list[_Metadata]:
    created = await store.create_room(Room(id=uuid4().hex, metadata={"v": value}))
    found = [created.metadata, (await _read_room(store, created.id)).metadata]
    updated = await store.update_room(room.model_copy(update={"metadata": {"v": value}}))
    found += [updated.metadata, (await _read_room(store, room.id)).metadata]
    patched = await store.patch_room_metadata(created.id, {"v": value})
    found += [patched.metadata if patched else {}, (await _read_room(store, created.id)).metadata]
    await store.delete_room(created.id)
    return found


async def _read_room(store: ConversationStore, room_id: str) -> Room:
    read = await store.get_room(room_id)
    assert read is not None
    return read


async def _participant_metadata(
    store: ConversationStore, room: Room, value: object
) -> list[_Metadata]:
    fresh = Participant(id="p", room_id=room.id, channel_id="sms", metadata={"v": value})
    found = []
    for write in (store.add_participant, store.update_participant):
        written = await write(fresh)
        read = await store.get_participant(room.id, "p")
        found += [written.metadata, read.metadata if read else {}]
    return found


async def _binding_metadata(
    store: ConversationStore, room: Room, value: object
) -> list[_Metadata]:
    fresh = ChannelBinding(
        room_id=room.id, channel_id="sms", channel_type=ChannelType.SMS, metadata={"v": value}
    )
    found = []
    for write in (store.add_binding, store.update_binding):
        written = await write(fresh)
        read = await store.get_binding(room.id, "sms")
        found += [written.metadata, read.metadata if read else {}]
    return found


async def _binding_capabilities(
    store: ConversationStore, room: Room, value: object
) -> list[_Metadata]:
    fresh = ChannelBinding(
        room_id=room.id,
        channel_id="sms",
        channel_type=ChannelType.SMS,
        capabilities=ChannelCapabilities(custom={"v": value}),
    )
    found = []
    for write in (store.add_binding, store.update_binding):
        written = await write(fresh)
        read = await store.get_binding(room.id, "sms")
        found += [written.capabilities.custom, read.capabilities.custom if read else {}]
    return found


async def _task_metadata(store: ConversationStore, room: Room, value: object) -> list[_Metadata]:
    fresh = Task(id=uuid4().hex, room_id=room.id, title="t", metadata={"v": value})
    found = []
    for write in (store.add_task, store.update_task):
        written = await write(fresh)
        read = await store.get_task(fresh.id)
        found += [written.metadata, read.metadata if read else {}]
    observation = Observation(
        id=uuid4().hex, room_id=room.id, channel_id="ai", content="o", metadata={"v": value}
    )
    added = await store.add_observation(observation)
    return [*found, added.metadata, *(o.metadata for o in await store.list_observations(room.id))]


async def _private_state(store: ConversationStore, room: Room, value: object) -> list[_Metadata]:
    await store.set_private_state(room.id, "k", {"v": value})
    return [await store.get_private_state(room.id, "k") or {}]


async def _identity_metadata(
    store: ConversationStore, room: Room, value: object
) -> list[_Metadata]:
    created = await store.create_identity(Identity(id=uuid4().hex, metadata={"v": value}))
    read = await store.get_identity(created.id)
    return [created.metadata, read.metadata if read else {}]


# Each record whose metadata a store writes whole, an event's aside, written
# through each of its writes: the metadata each returns, then what a read gives.
_RECORD_METADATA = {
    "room": _room_metadata,
    "participant": _participant_metadata,
    "binding": _binding_metadata,
    "binding's capabilities": _binding_capabilities,
    "task and observation": _task_metadata,
    "identity": _identity_metadata,
    "room's private state": _private_state,
}


@pytest.mark.parametrize("record", list(_RECORD_METADATA))
async def test_a_record_s_metadata_is_written_in_its_json_form(
    contract_store: ConversationStore, record: str
) -> None:
    """RFC §1.4: a room's, a participant's, a binding's, a task's, an
    observation's and an identity's metadata, and a room's private state
    (RMK-2542), are written in their JSON form by each write of the three
    stores, as an event's free members are: an
    instant in UTC, bytes as their UTF-8 text, a tuple as an array, an enum
    member as its value (HITL 511eeb91, C). The in-memory store kept the
    objects, SQLite kept the instant's offset and returned the objects, and
    Postgres refused an instant or bytes with Python's TypeError."""
    at = datetime(2026, 1, 2, 5, 4, 5, tzinfo=timezone(timedelta(hours=2)))
    # One key a level: Postgres's jsonb orders an object's keys its own way.
    value = [at, "café".encode(), {1: ("a", _Shade.RED)}]
    written = ["2026-01-02T03:04:05Z", "café", {"1": ["a", "red"]}]
    room = await contract_store.create_room(Room(id=uuid4().hex))
    try:
        found = await _RECORD_METADATA[record](contract_store, room, value)
    finally:
        await contract_store.delete_room(room.id)

    assert found
    # By their repr: an enum member equals its value, and is no JSON value.
    assert [repr(metadata.get("v")) for metadata in found] == [repr(written)] * len(found)


# Each record's first write, given metadata with no JSON form, and how the
# refusal names where it sits.
_METADATA_REFUSED = {
    "room": (
        lambda store, room, m: store.create_room(Room(id=uuid4().hex, metadata=m)),
        "a room's metadata",
    ),
    "room patch": (
        lambda store, room, m: store.patch_room_metadata(room.id, m),
        "a room's metadata",
    ),
    "participant": (
        lambda store, room, m: store.add_participant(
            Participant(id="p", room_id=room.id, channel_id="sms", metadata=m)
        ),
        "a participant's metadata",
    ),
    "binding": (
        lambda store, room, m: store.add_binding(
            ChannelBinding(
                room_id=room.id, channel_id="sms", channel_type=ChannelType.SMS, metadata=m
            )
        ),
        "a binding's metadata",
    ),
    "binding's capabilities": (
        lambda store, room, m: store.add_binding(
            ChannelBinding(
                room_id=room.id,
                channel_id="sms",
                channel_type=ChannelType.SMS,
                capabilities=ChannelCapabilities(custom=m),
            )
        ),
        "a binding's capabilities' key \"custom\"",
    ),
    "task": (
        lambda store, room, m: store.add_task(
            Task(id=uuid4().hex, room_id=room.id, title="t", metadata=m)
        ),
        "a task's metadata",
    ),
    "observation": (
        lambda store, room, m: store.add_observation(
            Observation(id=uuid4().hex, room_id=room.id, channel_id="ai", content="o", metadata=m)
        ),
        "an observation's metadata",
    ),
    "identity": (
        lambda store, room, m: store.create_identity(Identity(id=uuid4().hex, metadata=m)),
        "an identity's metadata",
    ),
    "room's private state": (
        lambda store, room, m: store.set_private_state(room.id, "k", m),
        "a room's private state",
    ),
}


@pytest.mark.parametrize("record", list(_METADATA_REFUSED))
async def test_a_record_s_metadata_without_a_json_form_is_refused(
    contract_store: ConversationStore, record: str
) -> None:
    """RFC §1.4: metadata holding a value with no faithful JSON form (bytes
    that are no UTF-8, an object pydantic cannot write, NaN) is refused with
    ``ValueError`` by each store, naming where it sits and its type, never
    the value, and nothing is written. The in-memory store kept it, SQLite
    refused it in pydantic's words and wrote NaN as null, and Postgres
    failed with Python's TypeError."""
    write, where = _METADATA_REFUSED[record]
    room = await contract_store.create_room(Room(id=uuid4().hex, metadata={"kept": 1}))
    try:
        refusals = []
        for held in ({"blob": b"\xffs3cr3t"}, {"token": [_Secret()]}, {"score": math.nan}):
            with pytest.raises(ValueError) as refused:
                await write(contract_store, room, held)
            refusals.append(str(refused.value))
        read = await contract_store.get_room(room.id)
        written = [
            await contract_store.list_participants(room.id),
            await contract_store.list_bindings(room.id),
            await contract_store.list_tasks(room.id),
            await contract_store.list_observations(room.id),
            await contract_store.get_private_state(room.id, "k"),
        ]
    finally:
        await contract_store.delete_room(room.id)

    assert refusals == [
        f"{where} holds a value of type bytes, which has no JSON form",
        f"{where} holds a value of type _Secret, which has no JSON form",
        f"{where} holds a non-finite number, which has no JSON form",
    ]
    assert read is not None and read.metadata == {"kept": 1}
    assert written == [[], [], [], [], None]


async def test_a_value_is_written_without_building_it_again(
    contract_store: ConversationStore,
) -> None:
    """A dataclass a free member holds is written in its JSON form, its
    instant in UTC, without running its construction again: the caller's
    object stays as it was. Rebuilt with dataclasses.replace, it ran its
    __post_init__ a second time, and one taking an InitVar refused."""
    built = _Built(at=datetime(2026, 1, 2, 5, 4, 5, tzinfo=timezone(timedelta(hours=2))), seed=1)
    room = await contract_store.create_room(Room(id=uuid4().hex))
    try:
        event = make_event(room_id=room.id)
        event.metadata = {"built": built}
        written = await contract_store.commit_event(room.id, event)
    finally:
        await contract_store.delete_room(room.id)

    assert written.metadata == {"built": {"at": "2026-01-02T03:04:05Z", "runs": [1]}}
    assert built.runs == [1]


async def _create_room_at(store: ConversationStore, room: Room, at: datetime) -> object:
    fresh = Room(id=uuid4().hex)
    fresh.created_at = at
    return await store.create_room(fresh)


async def _commit_event_at(store: ConversationStore, room: Room, at: datetime) -> object:
    fresh = make_event(room_id=room.id)
    fresh.created_at = at
    return await store.commit_event(room.id, fresh)


@pytest.mark.parametrize(
    ("write", "refusal"),
    [
        (
            _create_room_at,
            "Room.created_at holds a value of type datetime, which has no JSON form",
        ),
        # An event's members are read back by its model first (RMK-2530).
        (
            _commit_event_at,
            "an event's member created_at is refused (value_error), not a value of type datetime",
        ),
    ],
    ids=["room", "event"],
)
@pytest.mark.parametrize(
    "at",
    [
        datetime.min.replace(tzinfo=timezone(timedelta(hours=2))),
        datetime.max.replace(tzinfo=timezone(timedelta(hours=-2))),
    ],
    ids=["before year 1", "past year 9999"],
)
async def test_an_instant_with_no_utc_form_is_refused(
    contract_store: ConversationStore, write: Any, refusal: str, at: datetime
) -> None:
    """RFC §1.4: a typed instant set past its record's check whose UTC falls
    outside the years 1 to 9999 has no form, and each store refuses it with
    ``ValueError`` naming where it sits and its type, nothing written. An
    OverflowError escaped."""
    room = await contract_store.create_room(Room(id=uuid4().hex))
    try:
        with pytest.raises(ValueError) as refused:
            await write(contract_store, room, at)
        events = await contract_store.list_events(room.id)
    finally:
        await contract_store.delete_room(room.id)

    assert str(refused.value) == refusal
    assert events == []


async def test_a_voice_delivery_s_outcome_is_stored_without_its_inbound_result(
    contract_store: ConversationStore,
) -> None:
    """A voice delivery's outcome is stored in its record's form, which
    leaves out the caller's inbound result: each store reads back none. The
    in-memory store kept it, its event's metadata unformed."""
    room = await contract_store.create_room(Room(id=uuid4().hex))
    try:
        claimed = await contract_store.claim_voice_delivery(
            VoiceDeliveryRecord(
                room_id=room.id,
                channel_id="v",
                session_id="s",
                idempotency_key="k",
                content_hash="h",
            )
        )
        event = make_event(room_id=room.id)
        event.metadata = {"at": datetime(2026, 1, 2, 5, 4, 5, tzinfo=timezone(timedelta(hours=2)))}
        outcome = DeliveryOutcome(status="sent", inbound=InboundResult(event=event))
        completed = await contract_store.complete_voice_delivery(
            claimed.model_copy(update={"outcome": outcome})
        )
        read = await contract_store.get_voice_delivery(room.id, claimed.key_hash)
    finally:
        await contract_store.delete_room(room.id)

    assert completed
    assert read is not None and read.outcome is not None
    assert (read.outcome.status, read.outcome.inbound) == ("sent", None)


@pytest.mark.usefixtures("local_time_not_utc")
async def test_a_time_bound_set_past_its_check_is_read_in_utc(
    contract_store: ConversationStore,
) -> None:
    """RFC §1.4: an event filter's time bound set past its check without an
    offset is read as UTC by each store, as the filter's check reads one.
    SQLite, Postgres and the in-memory store read it as the machine's local
    time, five hours off here, and found the other event."""
    room = await contract_store.create_room(Room(id=uuid4().hex))
    try:
        early, late = [
            await contract_store.add_event(
                make_event(room_id=room.id, index=i, created_at=_AT + timedelta(hours=3 * i))
            )
            for i in (0, 1)
        ]
        after, before = EventFilter(), EventFilter()
        after.after_time = before.before_time = (_AT + timedelta(hours=1)).replace(tzinfo=None)
        found = {
            name: (
                [e.id for e in await contract_store.list_events(room.id, event_filter=bound)],
                await contract_store.get_event_count(room.id, event_filter=bound),
            )
            for name, bound in (("after", after), ("before", before))
        }
    finally:
        await contract_store.delete_room(room.id)

    assert found == {"after": ([late.id], 1), "before": ([early.id], 1)}


@pytest.mark.parametrize("blank", ["", "   "], ids=["empty", "spaces"])
async def test_a_blank_key_is_no_key(contract_store: ConversationStore, blank: str) -> None:
    """RFC §13.4: a blank idempotency key is no key. Two messages carrying it
    are both processed, neither a replay of the other, and two events
    committed directly with it are both stored, each with no key."""
    kit = RoomKit(store=contract_store)
    kit.register_channel(SMSChannel("sms", provider=MockSMSProvider()))
    rooms: set[str] = set()
    try:
        results = [
            await kit.process_inbound(
                InboundMessage(
                    channel_id="sms",
                    sender_id="+15550000001",
                    content=TextContent(body=body),
                    idempotency_key=blank,
                )
            )
            for body in ("one", "two")
        ]
        assert [(r.blocked, r.duplicate) for r in results] == [(False, False), (False, False)]
        assert results[0].event is not None and results[1].event is not None
        assert results[0].event.id != results[1].event.id
        room = await contract_store.create_room(Room(id=uuid4().hex))
        rooms = {results[0].event.room_id, room.id}
        direct = [
            await contract_store.commit_event(
                room.id, make_event(room_id=room.id, channel_id="sms", idempotency_key=blank)
            )
            for _ in range(2)
        ]
        stored = [await contract_store.get_event(event.id) for event in direct]
        assert [e.idempotency_key if e else "missing" for e in stored] == [None, None]
    finally:
        for room_id in rooms:
            await contract_store.delete_room(room_id)
        await kit.close()


async def test_a_deleted_participant_is_gone_and_found_in_no_room(
    contract_store: ConversationStore,
) -> None:
    """RFC §14.1 ``delete_participant``, as roomkit-rs's store has it
    (RMK-1021 item 23): the room no longer holds the participant, and no
    room is found by their id; deleting one the room does not have changes
    nothing. The store had no such call."""
    room = await contract_store.create_room(Room(id=uuid4().hex))
    for pid in ("p-1", "p-2"):
        await contract_store.add_participant(
            Participant(id=pid, room_id=room.id, channel_id="sms", display_name=pid)
        )

    await contract_store.delete_participant(room.id, "p-1")
    await contract_store.delete_participant(room.id, "p-missing")

    assert [p.id for p in await contract_store.list_participants(room.id)] == ["p-2"]
    assert await contract_store.get_participant(room.id, "p-1") is None
    assert await contract_store.find_room_id_by_participant("sms", "p-1") is None


def test_a_store_commits_and_advances_the_cursor_atomically_itself() -> None:
    """RFC §14.1, §14.3: a commit is one transaction and the delivered cursor
    a compare-and-set, which only the store can make so (RMK-1021 item 16).
    A store written outside RoomKit that left either to the base class got a
    read-then-write its own docstring warned against; both are abstract."""
    assert {"commit_event", "advance_delivered_index"} <= ConversationStore.__abstractmethods__


def _event_writes(store: Any, room_id: str) -> dict[str, tuple[Any, str]]:
    """An event's writes given a text no UTF-8 holds, in its body or its
    key, and the record a refusal names. Every store refuses that event
    before its driver, by the member (:data:`_REFUSED_HOW`, RMK-2543);
    a delivery record of an event whose id holds one meets the driver."""

    async def update_event() -> Any:
        held = await store.commit_event(room_id, make_event(room_id=room_id))
        return await store.update_event(
            held.model_copy(update={"content": TextContent(body=LONE)})
        )

    return {
        "add_event's body": (
            lambda: store.add_event(make_event(room_id=room_id, body=LONE, index=90)),
            "an event",
        ),
        "commit_event's key": (
            lambda: store.commit_event(room_id, make_event(room_id=room_id, idempotency_key=LONE)),
            "an event",
        ),
        "add_event_auto_index's body": (
            lambda: store.add_event_auto_index(room_id, make_event(room_id=room_id, body=LONE)),
            "an event",
        ),
        "update_event": (update_event, "an event"),
        "record_delivery_results": (
            lambda: store.record_delivery_results(room_id, LONE, {}),
            "an event",
        ),
    }


# How a refusal of a value says it: in the database's words, or, for a text
# no store keeps, in the store's own, before any driver (RMK-2543, RMK-2564).
_REFUSED_HOW = (
    r"(a value the database refuses \(\w+\)"
    r"|(the character U\+0000|a lone surrogate), which a store cannot keep)"
)


@pytest.mark.parametrize("unkept", list(_UNKEPT))
async def test_a_record_holding_a_text_no_store_keeps_is_never_written(
    contract_store: ConversationStore, unkept: str
) -> None:
    """RFC §14.3, RMK-2564: a record but an event, a room, a participant, a
    binding, an identity and its address, a verification and its request, a
    task, an observation, a read marker, a room's private state and a voice
    delivery, holding U+0000 or a lone surrogate in any of its texts is
    refused by each of its writes, as an event is: ``ValueError`` naming the
    record and its member, never the value, nothing written. Postgres
    refused it in its driver's words; the in-memory store kept both, SQLite
    kept a U+0000 and refused a lone surrogate in its driver's words."""
    char, what = _UNKEPT[unkept]
    room_id = await seed(contract_store)
    try:
        before = await written_records(contract_store, room_id)
        doors = unkept_writes(contract_store, room_id, char)
        outcomes: dict[str, str] = {}
        for door, (write, _) in doors.items():
            try:
                await write()
                outcomes[door] = "written"
            except Exception as error:
                outcomes[door] = f"{type(error).__name__}: {error}"
        assert outcomes == {
            door: f"ValueError: {where} holds {what}, which a store cannot keep"
            for door, (_, where) in doors.items()
        }
        assert await written_records(contract_store, room_id) == before
    finally:
        await contract_store.delete_room(room_id)


async def test_a_value_a_store_refuses_is_never_quoted(
    contract_store: ConversationStore,
) -> None:
    """RFC §14.3: each door of a store, a record's write, delete or read,
    given a text no UTF-8 holds (a lone surrogate) or a JSON text with a NUL,
    takes it or refuses it with ``ValueError`` naming the record (``a room
    holds a value the database refuses (UnicodeEncodeError)``, its column
    after it where the driver names one), which holds nothing of the value
    in its traceback, its ``repr``, its arguments or its record for the
    turn backend, and has no cause or context. SQLite's driver refused it
    with a ``UnicodeEncodeError`` carrying the whole text in its arguments
    (RMK-2570), asyncpg's ``DataError`` in its words or its context
    (RMK-2542). An event holding one is refused before the driver, by its
    member (RMK-2543)."""
    store = contract_store
    room_id = await seed(store)
    doors = {
        door: (call, record_of(said))
        for door, (call, said) in {
            **refused_writes(store, room_id),
            **refused_reads(store, room_id),
        }.items()
    }
    doors.update(_event_writes(store, room_id))
    if isinstance(store, SQLiteStore):
        doors["search_events"] = (lambda: store.search_events(LONE), "an event")
    refused = {}
    for door, (call, record) in doors.items():
        try:
            await call()
        except Exception as error:
            named = re.fullmatch(
                rf"{re.escape(record)}('s [\w ']+)? holds {_REFUSED_HOW}",
                str(error),
            )
            refused[door] = (
                type(error) is ValueError and named is not None,
                quotes_the_value(error),
                error.__cause__ is not None or error.__context__ is not None,
            )
    assert {door: seen for door, seen in refused.items() if seen != (True, False, False)} == {}
