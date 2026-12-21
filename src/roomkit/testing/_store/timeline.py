"""The requested window determines the rows, never their presentation order."""

from __future__ import annotations

from datetime import timedelta

from roomkit.models.enums import ChannelType, EventStatus, EventType
from roomkit.models.event import RoomEvent
from roomkit.models.store_filter import EventFilter
from roomkit.store.base import ConversationStore

from ._common import ROOM, START, Check, event, refuses, room, same


def _indexes(page: list[RoomEvent]) -> list[int]:
    return [item.index for item in page]


async def _rows(store: ConversationStore, *, blocked: bool = False) -> None:
    await room(store)
    for i in (5, 0, 4, 1, 3, 2):
        status = EventStatus.BLOCKED if blocked and i in (1, 4) else EventStatus.DELIVERED
        await store.add_event(event(i, status=status))


async def _short_page(store: ConversationStore) -> None:
    await _rows(store)
    same(
        _indexes(await store.list_events(ROOM, newest_first=True)),
        list(range(6)),
        "short latest page",
    )


async def _windows(store: ConversationStore) -> None:
    await _rows(store)
    for newest in (False, True):
        page = await store.list_events(ROOM, offset=1, limit=2, newest_first=newest)
        same(_indexes(page), [3, 4] if newest else [1, 2], "page by offset")
        for before, after in [(4, None), (None, 1)]:
            page = await store.list_events(
                ROOM,
                offset=99,
                limit=2,
                before_index=before,
                after_index=after,
                newest_first=newest,
            )
            same(_indexes(page), [2, 3], "cursor ignores offset")
        same(await store.list_events(ROOM, newest_first=newest, limit=0), [], "empty window")


async def _high_cursor(store: ConversationStore) -> None:
    await _rows(store)
    same(await store.list_events(ROOM, after_index=99), [], "past the end")
    same(_indexes(await store.list_events(ROOM, before_index=99, limit=2)), [4, 5], "before end")


async def _both_cursors(store: ConversationStore) -> None:
    await _rows(store)
    await refuses(ValueError, store.list_events(ROOM, before_index=4, after_index=1))


async def _blocked(store: ConversationStore) -> None:
    await _rows(store, blocked=True)
    same(_indexes(await store.list_events(ROOM, limit=2)), [0, 2], "first visible page")
    same(
        _indexes(await store.list_events(ROOM, newest_first=True, limit=2)),
        [3, 5],
        "last visible page",
    )
    same(
        _indexes(await store.list_events(ROOM, before_index=5, limit=2)), [2, 3], "before visible"
    )
    all_rows = EventFilter(include_blocked=True)
    same(
        _indexes(await store.list_events(ROOM, newest_first=True, limit=2, event_filter=all_rows)),
        [4, 5],
        "blocked included",
    )


async def _varied(store: ConversationStore) -> None:
    await room(store)
    rows = [event(i) for i in range(8)]
    rows[1].type = EventType.SYSTEM
    rows[2].source.channel_id = "ws"
    rows[2].source.channel_type = ChannelType.WEBSOCKET
    rows[3].source.participant_id = "alice"
    rows[4].correlation_id = "turn"
    rows[5].responds_to = "evt_0"
    rows[6].parent_event_id = "evt_0"
    rows[7].visibility = "transport"
    for row in rows:
        await store.add_event(row)


async def _criteria(store: ConversationStore) -> None:
    await _varied(store)
    criteria: list[tuple[EventFilter, list[int]]] = [
        (EventFilter(event_types=[EventType.SYSTEM]), [1]),
        (
            EventFilter(
                event_types=[EventType.MESSAGE, EventType.SYSTEM],
                exclude_types=[EventType.MESSAGE],
            ),
            [1],
        ),
        (EventFilter(source_channel_id="missing"), []),
        (EventFilter(source_channel_id="ws"), [2]),
        (EventFilter(source_channel_type=ChannelType.WEBSOCKET), [2]),
        (EventFilter(participant_id="alice"), [3]),
        (EventFilter(correlation_id="turn"), [4]),
        (EventFilter(responds_to="evt_0"), [5]),
        (EventFilter(parent_event_id="evt_0"), [6]),
        (EventFilter(top_level_only=True), [0, 1, 2, 3, 4, 5, 7]),
        (EventFilter(visibility="transport"), [7]),
        (
            EventFilter(
                after_time=START + timedelta(seconds=1), before_time=START + timedelta(seconds=5)
            ),
            [2, 3, 4],
        ),
    ]
    for criterion, expected in criteria:
        same(
            _indexes(await store.list_events(ROOM, event_filter=criterion)),
            expected,
            f"page for {criterion}",
        )
        same(await store.get_event_count(ROOM, criterion), len(expected), f"count for {criterion}")


async def _visibility(store: ConversationStore) -> None:
    await _varied(store)
    same(
        _indexes(await store.list_events(ROOM, visibility_filter="transport")),
        [7],
        "transport visibility",
    )
    rows = await store.list_events(
        ROOM, visibility_filter="transport", event_filter=EventFilter(visibility="all")
    )
    same(_indexes(rows), list(range(7)), "filter overrides visibility")
    same(await store.list_events(ROOM, visibility_filter="sms"), [], "exact match")


async def _invalid_filter(store: ConversationStore) -> None:
    await _varied(store)
    # Python checks these constraints when constructing the query.
    for values in [
        {"after_time": START, "before_time": START},
        {"after_time": START, "before_time": START - timedelta(seconds=1)},
        {"top_level_only": True, "parent_event_id": "evt_0"},
    ]:
        try:
            EventFilter.model_validate(values)
        except ValueError:
            continue
        raise AssertionError(f"invalid filter accepted: {values!r}")


CHECKS: tuple[Check, ...] = (
    _short_page,
    _windows,
    _high_cursor,
    _both_cursors,
    _blocked,
    _criteria,
    _visibility,
    _invalid_filter,
)
