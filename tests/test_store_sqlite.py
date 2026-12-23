"""Tests for SQLiteStore.

The behavioural contract is the one ``InMemoryStore`` defines, so the whole
memory suite runs again here against SQLite — the module-level ``store``
fixture shadows the conftest one for every inherited test class. SQLite-only
behaviour (persistence across connections, FTS5 search) gets its own tests.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from pathlib import Path

import pytest
from roomkit_providers.store import SQLiteSchemaError, SQLiteStore

from roomkit import (
    AddressLinkedError,
    IdentityNotFoundError,
    ParticipantNotFoundError,
    RoomKit,
    RoomNotFoundError,
)
from roomkit.core.exceptions import IdempotencyKeyTakenError
from roomkit.models.enums import EventStatus, EventType, RoomStatus
from roomkit.models.event import DeleteContent
from roomkit.models.identity import Identity
from roomkit.models.participant import Participant
from roomkit.models.room import Room
from roomkit.models.store_filter import RoomFilter
from tests.conftest import make_event
from tests.test_store_memory import (
    TestBindingOperations,
    TestConnectionTenure,
    TestCursorPagination,
    TestDeleteEvent,
    TestDeleteRoomCleanup,
    TestEventOperations,
    TestEventOwnership,
    TestFindLatestRoomIndex,
    TestFindRooms,
    TestIdentityOperations,
    TestListEventsVisibilityFilter,
    TestObservationOperations,
    TestParticipantOperations,
    TestReadTracking,
    TestRoomOperations,
    TestTaskOperations,
)

__all__ = [
    "TestBindingOperations",
    "TestConnectionTenure",
    "TestCursorPagination",
    "TestDeleteEvent",
    "TestDeleteRoomCleanup",
    "TestEventOperations",
    "TestEventOwnership",
    "TestFindLatestRoomIndex",
    "TestFindRooms",
    "TestIdentityOperations",
    "TestListEventsVisibilityFilter",
    "TestObservationOperations",
    "TestParticipantOperations",
    "TestReadTracking",
    "TestRoomOperations",
    "TestTaskOperations",
]


@pytest.fixture
async def store(tmp_path):
    s = SQLiteStore(tmp_path / "test.db")
    yield s
    await s.close()


class TestPersistence:
    async def test_data_survives_a_close_and_reopen(self, tmp_path) -> None:
        path = tmp_path / "persist.db"
        store = SQLiteStore(path)
        await store.create_room(Room(id="r1"))
        await store.commit_event("r1", make_event(room_id="r1", body="premier message"))
        await store.close()

        reopened = SQLiteStore(path)
        try:
            room = await reopened.get_room("r1")
            assert room is not None
            assert room.event_count == 1
            events = await reopened.get_conversation("r1")
            assert [e.content.body for e in events] == ["premier message"]
        finally:
            await reopened.close()

    async def test_close_is_idempotent(self, tmp_path) -> None:
        store = SQLiteStore(tmp_path / "x.db")
        await store.create_room(Room(id="r1"))
        await store.close()
        await store.close()

    @pytest.mark.parametrize("version", range(1, 12))
    async def test_legacy_file_needs_an_explicit_upgrade(self, tmp_path, version: int) -> None:
        path = tmp_path / "legacy.db"
        conn = sqlite3.connect(path)
        try:
            conn.execute(f"PRAGMA user_version={version}")
        finally:
            conn.close()
        before = path.read_bytes()
        store = SQLiteStore(path)
        try:
            with pytest.raises(SQLiteSchemaError, match=f"version {version} is older"):
                await store.get_room("r1")
        finally:
            await store.close()
        assert path.read_bytes() == before

    async def test_newer_schema_is_rejected_without_relabelling(self, tmp_path) -> None:
        path = tmp_path / "future.db"
        conn = sqlite3.connect(path)
        conn.execute("PRAGMA user_version=999")
        conn.close()

        store = SQLiteStore(path)
        with pytest.raises(SQLiteSchemaError, match="newer"):
            await store.get_room("r1")
        await store.close()

        conn = sqlite3.connect(path)
        try:
            assert conn.execute("PRAGMA user_version").fetchone()[0] == 999
        finally:
            conn.close()

    async def test_a_v12_file_ties_its_search_rows_to_their_events(self, tmp_path) -> None:
        """RMK-1031: a v12 file's search rows were written by `event_id`, their
        rowids their own. The migration gives each its event row's rowid, so
        an edit replaces the old text; a row naming no event is dropped."""
        path = tmp_path / "v12.db"
        store = SQLiteStore(path)
        await store.create_room(Room(id="r1"))
        event = await store.commit_event("r1", make_event(room_id="r1", body="old wording"))
        await store.close()
        conn = sqlite3.connect(path)
        conn.executescript(
            f"""DELETE FROM events_fts;
            INSERT INTO events_fts(rowid, text, event_id, room_id)
                VALUES (900, 'old wording', '{event.id}', 'r1'), (901, 'orphan', 'gone', 'r1');
            PRAGMA user_version=12;"""
        )
        conn.close()

        store = SQLiteStore(path)
        try:
            found = [e.id for e in await store.search_events("wording")]
            updated = event.model_copy(deep=True)
            updated.content.body = "new phrasing"
            await store.update_event(updated)
            stale = await store.search_events("wording")
            fresh = [e.id for e in await store.search_events("phrasing")]
        finally:
            await store.close()
        conn = sqlite3.connect(path)
        try:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            rows = conn.execute("SELECT event_id FROM events_fts").fetchall()
        finally:
            conn.close()
        assert (found, stale, fresh, version, rows) == (
            [event.id],
            [],
            [event.id],
            14,
            [(event.id,)],
        )

    async def test_two_connections_allocate_one_monotonic_sequence(self, tmp_path) -> None:
        path = tmp_path / "shared.db"
        first = SQLiteStore(path)
        second = SQLiteStore(path)
        await first.create_room(Room(id="r1"))
        try:
            committed = await asyncio.gather(
                *(
                    (first if i % 2 == 0 else second).commit_event(
                        "r1", make_event(room_id="r1", body=f"message {i}")
                    )
                    for i in range(20)
                )
            )
            assert sorted(event.index for event in committed) == list(range(20))
        finally:
            await first.close()
            await second.close()

    async def test_duplicate_idempotency_key_is_rejected_across_connections(
        self, tmp_path
    ) -> None:
        path = tmp_path / "idempotency.db"
        first = SQLiteStore(path)
        second = SQLiteStore(path)
        await first.create_room(Room(id="r1"))
        one = make_event(room_id="r1", body="one", idempotency_key="same")
        two = make_event(room_id="r1", body="two", idempotency_key="same")
        try:
            results = await asyncio.gather(
                first.commit_event("r1", one),
                second.commit_event("r1", two),
                return_exceptions=True,
            )
            assert sum(isinstance(result, IdempotencyKeyTakenError) for result in results) == 1
            assert len(await first.list_events("r1")) == 1
        finally:
            await first.close()
            await second.close()

    async def test_framework_warns_that_shared_sqlite_needs_distributed_lock(
        self, tmp_path, caplog
    ) -> None:
        store = SQLiteStore(tmp_path / "warning.db")
        with caplog.at_level(logging.WARNING, logger="roomkit"):
            RoomKit(store=store)
        assert "safe only in a single process" in caplog.text
        await store.close()


class TestFullTextSearch:
    async def test_a_negative_limit_is_refused(self, store: SQLiteStore) -> None:
        """RFC §14.1 (RMK-2582): as every read taking a limit, before
        anything is read; SQLite's LIMIT read it as no limit."""
        with pytest.raises(ValueError) as refused:
            await store.search_events("hello", limit=-1)
        assert str(refused.value) == "limit must not be negative, got -1"

    async def test_search_finds_by_content_words(self, store: SQLiteStore) -> None:
        await store.create_room(Room(id="r1"))
        await store.commit_event("r1", make_event(room_id="r1", body="on a parlé du projet AEC"))
        await store.commit_event(
            "r1", make_event(room_id="r1", body="recette de tarte aux pommes")
        )

        hits = await store.search_events("projet AEC")
        assert [e.content.body for e in hits] == ["on a parlé du projet AEC"]

    async def test_search_scopes_to_a_room(self, store: SQLiteStore) -> None:
        await store.create_room(Room(id="r1"))
        await store.create_room(Room(id="r2"))
        await store.commit_event("r1", make_event(room_id="r1", body="meeting notes alpha"))
        await store.commit_event("r2", make_event(room_id="r2", body="meeting notes beta"))

        hits = await store.search_events("meeting", room_id="r2")
        assert [e.room_id for e in hits] == ["r2"]

    async def test_search_does_not_find_the_rows_the_room_refused(
        self, store: SQLiteStore
    ) -> None:
        """RFC §14.1 reaches the index too: a body a hook refused is stored
        BLOCKED, out of the timeline by default, and not findable by search."""
        await store.create_room(Room(id="r1"))
        await store.commit_event("r1", make_event(room_id="r1", body="the secret plan"))
        await store.commit_event(
            "r1",
            make_event(
                room_id="r1", body="the secret leak", status=EventStatus.BLOCKED, blocked_by="dlp"
            ),
        )

        hits = await store.search_events("secret")
        assert [e.content.body for e in hits] == ["the secret plan"]

    async def test_search_survives_hostile_query_syntax(self, store: SQLiteStore) -> None:
        await store.create_room(Room(id="r1"))
        await store.commit_event("r1", make_event(room_id="r1", body="hello world"))

        assert await store.search_events('"hello* (world -') != []
        assert await store.search_events("???") == []
        assert await store.search_events("") == []

    async def test_deleted_events_leave_the_index(self, store: SQLiteStore) -> None:
        await store.create_room(Room(id="r1"))
        event = await store.commit_event("r1", make_event(room_id="r1", body="ephemeral thing"))
        assert await store.search_events("ephemeral") != []

        await store.delete_event("r1", event.id)
        assert await store.search_events("ephemeral") == []

    async def test_a_soft_deleted_event_leaves_the_index(self, store: SQLiteStore) -> None:
        """A deleted message's text is withheld (RFC §10.3): the search
        finds it no more, while the stored record keeps it."""
        await store.create_room(Room(id="r1"))
        event = await store.commit_event("r1", make_event(room_id="r1", body="ephemeral thing"))
        delete = make_event(room_id="r1", status=EventStatus.DELIVERED).model_copy(
            update={"type": EventType.DELETE, "content": DeleteContent(target_event_id=event.id)}
        )
        deleted = event.model_copy(update={"metadata": {"deleted": True}})

        await store.commit_event("r1", delete, target=deleted)

        assert await store.search_events("ephemeral") == []
        stored = await store.get_event(event.id)
        assert stored is not None and stored.content == event.content

    async def test_updated_events_reindex(self, store: SQLiteStore) -> None:
        await store.create_room(Room(id="r1"))
        event = await store.commit_event("r1", make_event(room_id="r1", body="old wording"))
        updated = event.model_copy(deep=True)
        updated.content.body = "new phrasing"
        await store.update_event(updated)

        assert await store.search_events("wording") == []
        assert [e.id for e in await store.search_events("phrasing")] == [event.id]


class TestSearchIndexPlans:
    async def test_the_search_rows_are_written_by_rowid(
        self, store: SQLiteStore, tmp_path
    ) -> None:
        """The search index uses the event rowid across edits and deletes."""
        await store.create_room(Room(id="r1"))
        event = await store.commit_event("r1", make_event(room_id="r1", body="old wording"))
        updated = event.model_copy(deep=True)
        updated.content.body = "new phrasing"
        await store.update_event(updated)
        gone = await store.commit_event("r1", make_event(room_id="r1", body="ephemeral thing"))
        await store.delete_event("r1", gone.id)
        await store.close()
        conn = sqlite3.connect(tmp_path / "test.db")
        try:
            rows = conn.execute(
                "SELECT f.event_id, e.id FROM events_fts f LEFT JOIN events e ON e.rowid = f.rowid"
            ).fetchall()
            assert rows == [(event.id, event.id)]
        finally:
            conn.close()

        store = SQLiteStore(tmp_path / "test.db")
        try:
            await store.delete_room("r1")
        finally:
            await store.close()
        conn = sqlite3.connect(tmp_path / "test.db")
        try:
            assert conn.execute("SELECT COUNT(*) FROM events_fts").fetchone() == (0,)
        finally:
            conn.close()


class TestRoutingPlans:
    @pytest.mark.parametrize("identity_id", [None, "idn-1"], ids=["address", "identity"])
    async def test_the_participant_lookup_reads_through_indexes(
        self, store: SQLiteStore, tmp_path, identity_id: str | None
    ) -> None:
        """A sender's participant lookup (RFC §10.4 step 1) reads the rows
        naming it, by id or by identity, through indexes: the default router
        asks it of every new sender, and a scan of the table grows with every
        participant the file holds."""
        await store.create_room(Room(id="r1"))
        await store.add_participant(
            Participant(id="+1555", room_id="r1", channel_id="sms", identity_id="idn-1")
        )
        found = await store.find_room_id_by_participant(
            "sms", "+1555", identity_id, RoomFilter(statuses=[RoomStatus.ACTIVE])
        )

        assert found == "r1"
        await store.close()
        conn = sqlite3.connect(tmp_path / "test.db")
        try:
            column = "id" if identity_id is None else "json_extract(data, '$.identity_id')"
            plan = conn.execute(
                f"EXPLAIN QUERY PLAN SELECT room_id FROM participants WHERE {column} = ?",
                (identity_id or "+1555",),
            ).fetchall()
            assert any("SEARCH participants USING" in row[3] for row in plan), plan
        finally:
            conn.close()


def _insert_address(path: Path, *rows: tuple[str, str, str]) -> None:
    """Write legacy rows with the native driver closed.

    Python's sqlite3 and the native provider have independent file lock tables.
    """
    conn = sqlite3.connect(path)
    conn.executemany(
        "INSERT INTO identity_addresses (channel_type, address, identity_id, organization_id)"
        " VALUES ('sms', ?, ?, ?)",
        rows,
    )
    conn.commit()
    conn.close()


def _address_rows(path: Path) -> list[tuple[str, str, str]]:
    conn = sqlite3.connect(path)
    rows = conn.execute(
        "SELECT address, identity_id, organization_id FROM identity_addresses ORDER BY 1, 3"
    ).fetchall()
    conn.close()
    return rows


async def test_a_replacement_removes_a_row_of_another_scope_for_a_kept_address(
    tmp_path: Path,
) -> None:
    """An address it keeps, under its own organization: a row of another scope
    for the same address goes, not only stops resolving."""
    path = tmp_path / "scoped.db"
    store = SQLiteStore(path)
    identity = Identity(id="i1", organization_id="acme", channel_addresses={"sms": ["+1555"]})
    await store.create_identity(identity)
    await store.close()
    _insert_address(path, ("+1555", "i1", ""))
    store = SQLiteStore(path)
    await store.create_identity(identity)
    assert await store.resolve_identity("sms", "+1555", organization_id="acme") == identity
    await store.close()
    assert _address_rows(path) == [("+1555", "i1", "acme")]


@pytest.mark.parametrize(("held_in", "stored"), [("", "acme"), ("globex", "acme"), ("acme", None)])
async def test_a_row_of_another_scope_than_its_identity_resolves_for_nobody(
    tmp_path: Path, held_in: str, stored: str | None
) -> None:
    """RFC §17.2: an identity is read in its own organization only, whatever a
    row a file's migration left or a direct write says."""
    path = tmp_path / "scoped.db"
    store = SQLiteStore(path)
    await store.create_identity(Identity(id="i1", organization_id=stored))
    await store.close()
    _insert_address(path, ("+1555", "i1", held_in))
    store = SQLiteStore(path)
    for scope in (None, "acme", "globex"):
        assert await store.resolve_identity("sms", "+1555", organization_id=scope) is None
    await store.close()


async def test_opening_moves_an_unscoped_address_to_its_identity_s_organization(
    tmp_path: Path,
) -> None:
    """HITL 0f96a597, RFC §17.2: a row version 3's migration left unscoped moves to
    the organization of its identity, once, if the identity still declares the
    address; one whose organization holds the address already yields to that row. A
    link since revoked is not restored: its row goes, and the address is free (HITL
    6928c418). An identity of no organization keeps its unscoped row, and a row of
    another organization is left alone, which no read serves."""
    path = tmp_path / "older.db"
    store = SQLiteStore(path)
    bob = Identity(id="bob", organization_id="acme", channel_addresses={"sms": ["+2"]})
    carol = Identity(id="carol", channel_addresses={"sms": ["+3"]})
    for identity in (Identity(id="alice", organization_id="acme"), bob, carol):
        await store.create_identity(identity)
    await store.close()
    _insert_address(
        path,
        ("+1", "alice", ""),
        ("+2", "alice", ""),
        ("+4", "alice", "globex"),
        ("+5", "alice", ""),
    )
    conn = sqlite3.connect(path)
    conn.execute(
        "UPDATE identities SET data = json_set(data, '$.channel_addresses',"
        ' json(\'{"sms": ["+1", "+2"]}\')) WHERE id = \'alice\''
    )
    conn.execute("PRAGMA user_version=13")
    conn.commit()
    conn.close()

    reopened = SQLiteStore(path)
    moved = await reopened.resolve_identity("sms", "+1", organization_id="acme")
    assert moved is not None and moved.id == "alice"
    assert await reopened.resolve_identity("sms", "+1") is None
    for scope in (None, "acme"):
        assert await reopened.resolve_identity("sms", "+5", organization_id=scope) is None
    assert _address_rows(path) == [
        ("+1", "alice", "acme"),
        ("+2", "bob", "acme"),
        ("+3", "carol", ""),
        ("+4", "alice", "globex"),
    ]
    dana = Identity(id="dana", channel_addresses={"sms": ["+5"]})
    await reopened.create_identity(dana)
    assert await reopened.resolve_identity("sms", "+5") == dana
    await reopened.close()


async def test_the_rewrite_takes_only_a_list_for_a_declaration(tmp_path: Path) -> None:
    """A declaration no API writes (a text, a map) declares nothing: the row goes,
    as on Postgres, and the file still opens."""
    path = tmp_path / "older.db"
    store = SQLiteStore(path)
    await store.create_identity(Identity(id="alice", organization_id="acme"))
    await store.close()
    conn = sqlite3.connect(path)
    conn.executemany(
        "INSERT INTO identity_addresses (channel_type, address, identity_id, organization_id)"
        " VALUES (?, ?, 'alice', '')",
        [("sms", "a@b.c"), ("mms", "+2")],
    )
    # Text SQLite cannot read as JSON: json_each on it would raise, and stop the file
    # from opening.
    conn.execute(
        "UPDATE identities SET data = json_set(data, '$.channel_addresses',"
        ' json(\'{"sms": "a@b.c", "mms": {"k": "+2"}}\')) WHERE id = \'alice\''
    )
    conn.execute("PRAGMA user_version=13")
    conn.commit()
    conn.close()
    reopened = SQLiteStore(path)
    assert await reopened.resolve_identity("sms", "a@b.c", organization_id="acme") is None
    await reopened.close()
    assert _address_rows(path) == []


@pytest.mark.parametrize(("held_in", "stored"), [("", "acme"), ("globex", "acme"), ("acme", None)])
@pytest.mark.parametrize("taking", ["create_identity", "link_address"])
async def test_a_row_no_read_serves_leaves_its_address_free(
    tmp_path: Path, held_in: str, stored: str | None, taking: str
) -> None:
    """RFC §5.6: an address is refused for what another identity of the organization
    holds. A row an older release left, whose identity is of another organization,
    resolves for nobody: the organization's own identity takes the address."""
    path = tmp_path / "older.db"
    store = SQLiteStore(path)
    await store.create_identity(Identity(id="i1", organization_id=stored))
    await store.close()
    _insert_address(path, ("+1555", "i1", held_in))
    store = SQLiteStore(path)
    scope = held_in or None
    if taking == "create_identity":
        await store.create_identity(
            Identity(id="dana", organization_id=scope, channel_addresses={"sms": ["+1555"]})
        )
    else:
        await store.create_identity(Identity(id="dana", organization_id=scope))
        await store.link_address("dana", "sms", "+1555", organization_id=scope)
    resolved = await store.resolve_identity("sms", "+1555", organization_id=scope)
    await store.close()
    assert resolved is not None and resolved.id == "dana"
    assert _address_rows(path) == [("+1555", "dana", held_in)]


@pytest.mark.parametrize(
    "record",
    [
        '{"email": "a@globex.example"}',
        '{"id": "i1", "channel_addresses": "x"}',
        '["a@globex.example"]',
        b'\xff{"id": "i1", "email": "a@globex.example"}',
    ],
)
async def test_a_holder_the_model_cannot_read_keeps_its_address(
    tmp_path: Path, record: str | bytes
) -> None:
    """RFC §5.6: the refusal stands, and quotes no part of the holder's record, which
    may be another organization's: a record with no id, of the wrong type, or no object."""
    path = tmp_path / "older.db"
    store = SQLiteStore(path)
    await store.create_identity(Identity(id="i1", organization_id="globex"))
    await store.close()
    _spoil_the_record(path, record)
    _insert_address(path, ("+1555", "i1", "acme"))
    store = SQLiteStore(path)
    with pytest.raises(AddressLinkedError) as refused:
        await store.create_identity(
            Identity(id="dana", organization_id="acme", channel_addresses={"sms": ["+1555"]})
        )
    await store.close()
    assert "globex" not in str(refused.value)
    assert refused.value.__suppress_context__
    assert _address_rows(path) == [("+1555", "i1", "acme")]


_UNREADABLE_RECORDS = [
    '{"email": "a@globex.example"}',
    '{"id": "i1", "email": "a@globex.example", "channel_addresses": "x"}',
    '{"id": "i1", "channel_addresses": "a@globex.example"}',
    '["a@globex.example"]',
    '{"id": "i1", "channel_addresses": {"sms": ["+1555"], "SMS": "a@globex.example"}}',
    "not json, a@globex.example",
    b'\xff{"id": "i1", "email": "a@globex.example"}',
]


def _spoil_the_record(path: Path, record: str | bytes) -> None:
    """Writes *record* over the identity i1's, as text whatever it holds."""
    conn = sqlite3.connect(path)
    conn.execute("UPDATE identities SET data = CAST(? AS TEXT) WHERE id = 'i1'", (record,))
    conn.commit()
    conn.close()


@pytest.mark.parametrize("record", _UNREADABLE_RECORDS)
async def test_a_record_the_model_cannot_read_serves_no_read(
    tmp_path: Path, record: str | bytes, caplog: pytest.LogCaptureFixture
) -> None:
    """HITL 4ee4d298: it resolves to nobody, for any organization, and neither the caller
    nor the log reads the record, which may be another organization's."""
    path = tmp_path / "older.db"
    store = SQLiteStore(path)
    await store.create_identity(Identity(id="i1", organization_id="globex"))
    await store.close()
    _spoil_the_record(path, record)
    _insert_address(path, ("+1555", "i1", "acme"))
    store = SQLiteStore(path)
    with caplog.at_level(logging.WARNING, logger="roomkit.store.sqlite"):
        resolved = await store.resolve_identity("sms", "+1555", organization_id="acme")
    await store.close()
    assert resolved is None
    assert "i1" in caplog.text
    assert "globex" not in caplog.text
    assert "+1555" not in caplog.text


async def _read_by_id(store: SQLiteStore, door: str) -> object:
    """Reach the identity i1's record by its id through *door*; create_identity, the kit's
    resolve_participant and the store's link_address and unlink_address name no
    organization, as a caller naming one learns nothing of the record
    (test_resolve_participant_for_an_organization_finds_no_unreadable_identity,
    test_link_and_unlink_for_an_organization_find_no_unreadable_identity,
    test_create_identity_for_an_organization_finds_no_unreadable_identity)."""
    if door == "get_identity":
        return await store.get_identity("i1")
    if door == "create_identity":
        return await store.create_identity(Identity(id="i1"))
    if door == "link_address":
        return await store.link_address("i1", "sms", "+2")
    if door == "unlink_address":
        return await store.unlink_address("i1", "sms", "+2")
    kit = RoomKit(store=store)
    try:
        await store.create_room(Room(id="r1", organization_id="acme"))
        await store.add_participant(Participant(id="p1", room_id="r1", channel_id="sms"))
        return await kit.resolve_participant("r1", "p1", "i1")
    finally:
        await kit.close()


@pytest.mark.parametrize(
    "door",
    ["get_identity", "create_identity", "link_address", "unlink_address", "resolve_participant"],
)
@pytest.mark.parametrize("record", _UNREADABLE_RECORDS)
async def test_a_read_by_id_of_a_record_the_model_cannot_read_quotes_none_of_it(
    tmp_path: Path, record: str | bytes, door: str
) -> None:
    """HITL 47b7dfc6: the read fails with a fixed error, the id alone, whatever the
    caller's organization: the record may be another organization's."""
    path = tmp_path / "older.db"
    store = SQLiteStore(path)
    await store.create_identity(Identity(id="i1", organization_id="globex"))
    await store.close()
    _spoil_the_record(path, record)
    store = SQLiteStore(path)
    try:
        with pytest.raises(ValueError) as refused:
            await _read_by_id(store, door)
    finally:
        await store.close()
    assert str(refused.value) == "Identity i1 has a record the model cannot read"
    assert refused.value.__cause__ is None
    assert refused.value.__context__ is None


@pytest.mark.parametrize("missing", ["room", "participant"])
async def test_resolve_participant_checks_the_room_and_the_participant_first(
    tmp_path: Path, missing: str
) -> None:
    """HITL 70fef50d: the room's organization and the participant are checked before the
    identity is read, so that a caller of another organization, or one naming a
    participant the room lacks, learns nothing of an identity that cannot be read."""
    path = tmp_path / "older.db"
    store = SQLiteStore(path)
    await store.create_identity(Identity(id="i1", organization_id="globex"))
    await store.close()
    _spoil_the_record(path, _UNREADABLE_RECORDS[2])
    store = SQLiteStore(path)
    kit = RoomKit(store=store)
    try:
        if missing == "room":
            await store.create_room(Room(id="r1", organization_id="globex"))
            await store.add_participant(Participant(id="p1", room_id="r1", channel_id="sms"))
            error: type[Exception] = RoomNotFoundError
        else:
            await store.create_room(Room(id="r1", organization_id="acme"))
            error = ParticipantNotFoundError
        with pytest.raises(error):
            await kit.resolve_participant("r1", "p1", "i1", organization_id="acme")
    finally:
        await kit.close()


@pytest.mark.parametrize("organization_id", ["globex", "acme"])
async def test_resolve_participant_for_an_organization_finds_no_unreadable_identity(
    tmp_path: Path, organization_id: str
) -> None:
    """HITL 3f36d6c8: a caller naming an organization reads IdentityNotFoundError for a
    record the model cannot read, which proves no organization, even its own: the
    store's fixed error would tell another organization that the id exists (RFC §17.2).
    Nothing is written."""
    path = tmp_path / "older.db"
    store = SQLiteStore(path)
    await store.create_identity(Identity(id="i1", organization_id="globex"))
    await store.close()
    _spoil_the_record(path, _UNREADABLE_RECORDS[2])
    store = SQLiteStore(path)
    await store.create_room(Room(id="r1", organization_id=organization_id))
    participant = Participant(id="p1", room_id="r1", channel_id="sms")
    await store.add_participant(participant)
    kit = RoomKit(store=store)
    try:
        with pytest.raises(IdentityNotFoundError) as refused:
            await kit.resolve_participant("r1", "p1", "i1", organization_id=organization_id)
        assert await store.get_participant("r1", "p1") == participant
    finally:
        await kit.close()
    assert str(refused.value) == "Identity i1 not found"
    assert refused.value.__context__ is None


@pytest.mark.parametrize("organization_id", ["globex", "acme"])
@pytest.mark.parametrize("door", ["link_address", "unlink_address"])
async def test_link_and_unlink_for_an_organization_find_no_unreadable_identity(
    tmp_path: Path, door: str, organization_id: str
) -> None:
    """HITL 7cb63f4f: a caller naming an organization reads IdentityNotFoundError for a
    record the model cannot read, which proves no organization, even its own: the
    store's fixed error would tell another organization that the id exists (RFC §17.2).
    Nothing is written."""
    path = tmp_path / "older.db"
    store = SQLiteStore(path)
    identity = Identity(id="i1", organization_id="globex", channel_addresses={"sms": ["+1555"]})
    await store.create_identity(identity)
    record = _UNREADABLE_RECORDS[2]
    await store.close()
    _spoil_the_record(path, record)
    store = SQLiteStore(path)
    # A link of an address no row holds, an unlink of the one it holds: a write before
    # the refusal would show in the rows.
    address = "+2" if door == "link_address" else "+1555"
    try:
        with pytest.raises(IdentityNotFoundError) as refused:
            await getattr(store, door)("i1", "sms", address, organization_id=organization_id)
    finally:
        await store.close()
    assert str(refused.value) == "Identity i1 not found"
    assert refused.value.__context__ is None
    assert _address_rows(path) == [("+1555", "i1", "globex")]
    conn = sqlite3.connect(path)
    assert conn.execute("SELECT data FROM identities WHERE id = 'i1'").fetchone() == (record,)
    conn.close()


@pytest.mark.parametrize("organization_id", ["globex", "acme"])
async def test_create_identity_for_an_organization_finds_no_unreadable_identity(
    tmp_path: Path, organization_id: str
) -> None:
    """HITL cc6072ea: an identity created for an organization over an id whose record the
    model cannot read reads IdentityNotFoundError, as over a readable record of another
    organization: the record proves no organization, even the caller's own, and the
    store's fixed error would tell another organization that the record cannot be read
    (RFC §17.2). Nothing is written."""
    path = tmp_path / "older.db"
    store = SQLiteStore(path)
    identity = Identity(id="i1", organization_id="globex", channel_addresses={"sms": ["+1555"]})
    await store.create_identity(identity)
    record = _UNREADABLE_RECORDS[2]
    await store.close()
    _spoil_the_record(path, record)
    store = SQLiteStore(path)
    replacing = Identity(
        id="i1", organization_id=organization_id, channel_addresses={"sms": ["+2"]}
    )
    try:
        with pytest.raises(IdentityNotFoundError) as refused:
            await store.create_identity(replacing)
    finally:
        await store.close()
    assert str(refused.value) == "Identity i1 not found"
    assert refused.value.__context__ is None
    assert _address_rows(path) == [("+1555", "i1", "globex")]
    conn = sqlite3.connect(path)
    assert conn.execute("SELECT data FROM identities WHERE id = 'i1'").fetchone() == (record,)
    conn.close()


async def test_an_unlink_removes_the_identity_s_rows_in_every_scope(tmp_path: Path) -> None:
    """RFC §5.6: a link revoked is revoked, a row a file's migration left in another
    scope with it, so that no later rewrite can restore it."""
    path = tmp_path / "unlink.db"
    store = SQLiteStore(path)
    identity = Identity(id="i1", organization_id="acme", channel_addresses={"sms": ["+1"]})
    await store.create_identity(identity)
    await store.close()
    _insert_address(path, ("+1", "i1", ""))
    store = SQLiteStore(path)
    await store.unlink_address("i1", "sms", "+1", organization_id="acme")
    await store.close()
    assert _address_rows(path) == []


async def test_an_overflow_of_the_store_s_own_is_no_value_the_database_refuses(
    tmp_path: Path,
) -> None:
    """RMK-2578: only sqlite3's refusal to bind an integer past SQLite's 64
    bits is the database refusing a value. A stored created_ts no datetime
    holds (a corrupt or foreign row), read back by get_thread_summaries,
    raises its own OverflowError, never a refusal in the database's words."""
    path = tmp_path / "s.db"
    store = SQLiteStore(str(path))
    await store.create_room(Room(id="r"))
    root = await store.add_event_auto_index("r", make_event(room_id="r", body="root"))
    reply = await store.add_event_auto_index(
        "r", make_event(room_id="r", body="reply", parent_event_id=root.id)
    )
    await store.close()
    conn = sqlite3.connect(path)
    try:
        conn.execute("UPDATE events SET created_ts = ? WHERE id = ?", (1e20, reply.id))
        conn.commit()
    finally:
        conn.close()

    store = SQLiteStore(path)
    try:
        with pytest.raises(OverflowError):
            await store.get_thread_summaries("r", [root.id])
    finally:
        await store.close()
