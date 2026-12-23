"""PostgreSQL implementation of ConversationStore using asyncpg.

Uses a proper relational schema with indexed columns for efficient
querying. All RoomKit models map to dedicated columns — no JSONB blob
storage for core fields.
"""

from __future__ import annotations

import contextvars
import json
import logging
from collections.abc import AsyncGenerator, Generator, Sequence
from contextlib import AbstractContextManager, asynccontextmanager, contextmanager
from datetime import UTC, datetime
from typing import Any

from roomkit.core.exceptions import (
    EventIndexTakenError,
    IdempotencyKeyTakenError,
    IdentityNotFoundError,
    RoomNotFoundError,
    TaskNotFoundError,
)
from roomkit.models._json_form import (
    json_formed,
    json_formed_private_state,
    json_formed_record,
    json_formed_results,
    json_formed_room_metadata,
)
from roomkit.models._time import in_utc
from roomkit.models.channel import ChannelBinding
from roomkit.models.enums import EventStatus, RoomStatus, VerificationStatus
from roomkit.models.event import RoomEvent, ThreadSummary
from roomkit.models.identity import Identity
from roomkit.models.participant import Participant
from roomkit.models.room import Room
from roomkit.models.store_filter import EventFilter, RoomFilter, includes_blocked
from roomkit.models.task import Observation, Task
from roomkit.models.verification import Verification, VerificationRequest
from roomkit.models.voice_delivery import VoiceDeliveryRecord
from roomkit.store._pg_pool import close_own_pool
from roomkit.store._withheld import values_withheld
from roomkit.store.base import (
    ConversationStore,
    address_linked,
    committed_state,
    deletes_edits,
    index_taken,
    is_marked_deleted,
    key_taken,
    participant_exists,
    participant_missing,
    participant_names,
    refuse_negative,
    refuse_unkept,
    refuse_unwritable,
    room_holds,
    room_taken,
    sender_names,
    target_gone,
    without_address,
)
from roomkit.store.postgres_mappers import (
    _row_to_binding,
    _row_to_event,
    _row_to_identity,
    _row_to_observation,
    _row_to_participant,
    _row_to_room,
    _row_to_task,
    _row_to_voice_delivery,
    _source_extra,
)
from roomkit.store.postgres_schema import (
    SCHEMA,
    V1_DETECT,
    V1_TABLES,
    V1_TO_V2_DROP,
)

logger = logging.getLogger("roomkit.store.postgres")

_SET_PRIVATE_STATE = """
WITH held AS MATERIALIZED (SELECT id FROM rooms WHERE id = $1 FOR KEY SHARE),
written AS (
    INSERT INTO private_state (room_id, key, value)
    SELECT id, $2, $3::jsonb FROM held
    ON CONFLICT (room_id, key) DO UPDATE SET value = EXCLUDED.value
)
UPDATE rooms SET metadata = metadata - $2::text
WHERE id IN (SELECT id FROM held) AND metadata ? $2::text
"""
"""A room's private state written under a key, and the copy its metadata
may still hold under the key removed, in one statement. The room's row is
held against deletion as it is read, once for both writes, before the
update changes it: a deletion that commits first leaves no row to write for,
and nothing is written, rather than the foreign key's violation of a room
read before it was deleted."""
_DROP_PRIVATE_STATE = """
WITH dropped AS (DELETE FROM private_state WHERE room_id = $1 AND key = $2)
UPDATE rooms SET metadata = metadata - $2::text WHERE id = $1 AND metadata ? $2::text
"""
"""A key of a room's private state removed, with its metadata's copy."""

# Read the index property itself. Quoted identifiers and predicates can contain
# "UNIQUE" even on a non-unique index.
_INDEX_UNIQUE = (
    "SELECT indisunique FROM pg_catalog.pg_index "
    "WHERE indexrelid = to_regclass(format('%I.%I', current_schema(), $1::text))"
)

# The definition of an index of the schema this session writes to: through
# search_path, another deployment's namesake would be read for ours.
_INDEX_DEF = (
    "SELECT indexdef FROM pg_indexes WHERE schemaname = current_schema() AND indexname = $1"
)


def _drop_own_index(name: str) -> str:
    """The statement dropping index *name* (one of this module's) of the
    schema this session writes to, if it is there, never another schema's
    namesake."""
    return (
        "DO $$ BEGIN EXECUTE format('DROP INDEX IF EXISTS %I.%I', current_schema(),"
        f" '{name}'); END $$"
    )


# Advisory-lock key serializing schema migrations across processes.
# Arbitrary constant; "room" in ASCII hex.
_MIGRATION_LOCK_KEY = 0x726F6F6D

# The connection ``PostgresStore.connection()`` bound to the current execution
# context, with the store that owns it — two stores in one process must not lend
# each other a connection from the wrong pool. Same ContextVar-plus-token shape
# as ``core.locks._held_rooms``, and for the same reentrancy reason.
#
# One difference matters: a child task inherits this binding, and a connection —
# unlike a held lock — cannot serve two coroutines at once. That is why
# ``connection()`` forbids spawning tasks inside its block.
_bound_connection: contextvars.ContextVar[tuple[object, Any] | None] = contextvars.ContextVar(
    "_store_bound_connection", default=None
)


@asynccontextmanager
async def _lend(conn: Any) -> AsyncGenerator[Any, None]:
    """Yield an already-checked-out connection without releasing it.

    Lets a call site written as ``async with self._acquire() as conn`` run on a
    borrowed connection unchanged.
    """
    yield conn


# The unique index of a key per room and source channel (RFC §13.4, §14.3).
_KEY_INDEX = "idx_events_idempotency_channel"


def _refuses_the_key(exc: Exception) -> bool:
    """Whether *exc* is the database refusing an event's key, which its
    source channel holds in the room: a unique violation on the key's index.
    One on ``events_pkey``, an id the store holds, is the driver's own
    error, which a caller catches as such; so is a refused key whose event
    id the store holds (:meth:`PostgresStore._a_held_id_as_such`)."""
    return (
        getattr(exc, "sqlstate", None) == "23505"
        and getattr(exc, "constraint_name", None) == _KEY_INDEX
    )


# The unique index of an event's index in its room (RFC §8.1).
_ROOM_INDEX = "idx_events_room_index"


def _refuses_the_index(exc: Exception) -> bool:
    """Whether *exc* is the database refusing an event's index, which
    another event holds in the room: a unique violation on the room's index.
    A refused index whose event id the store holds is a second write of that
    event (:meth:`PostgresStore._a_held_id_as_such`)."""
    return (
        getattr(exc, "sqlstate", None) == "23505"
        and getattr(exc, "constraint_name", None) == _ROOM_INDEX
    )


# The columns of each event write, in their parameters' order: what a
# refusal of one names in place of the value the driver's message carries.
_INSERT_COLUMNS = (
    "id",
    "room_id",
    "type",
    "content",
    "source_channel_id",
    "source_channel_type",
    "source_direction",
    "source_participant_id",
    "source_provider",
    "source_extra",
    "status",
    "visibility",
    "addressed_to",
    "response_visibility",
    "index",
    "chain_depth",
    "correlation_id",
    "parent_event_id",
    "idempotency_key",
    "blocked_by",
    "metadata",
    "channel_data",
    "created_at",
    "responds_to",
    "delivery_results",
)
_UPDATE_COLUMNS = (
    "id",
    "type",
    "content",
    "source_channel_id",
    "source_channel_type",
    "source_direction",
    "source_participant_id",
    "source_provider",
    "source_extra",
    "status",
    "visibility",
    "addressed_to",
    "response_visibility",
    "index",
    "chain_depth",
    "correlation_id",
    "parent_event_id",
    "idempotency_key",
    "blocked_by",
    "metadata",
    "channel_data",
    "created_at",
    "responds_to",
    "room_id",
)
_RECORD_COLUMNS = ("id", "room_id", "delivery_results")


async def _insert_event(conn: Any, event: RoomEvent, refused: type[Exception]) -> None:
    """Run the canonical ``events`` INSERT on *conn*.

    Shared by :meth:`PostgresStore.add_event`, ``add_event_auto_index`` and
    ``commit_event`` so the column list and parameter order can never drift
    between the three write paths. An event under a key its channel holds in
    the room raises :class:`~roomkit.core.exceptions.IdempotencyKeyTakenError`,
    one at an index another event holds
    :class:`~roomkit.core.exceptions.EventIndexTakenError`. A value the
    driver refuses, an error of *refused*, is raised without it
    (:func:`values_withheld`).
    """
    try:
        with values_withheld("an event", refused, _INSERT_COLUMNS):
            await _execute_insert(conn, event)
    except Exception as exc:
        if _refuses_the_key(exc):
            raise key_taken(event) from exc
        if _refuses_the_index(exc):
            raise index_taken(event) from exc
        raise


async def _execute_insert(conn: Any, event: RoomEvent) -> None:
    await conn.execute(
        "INSERT INTO events"
        " (id, room_id, type, content, source_channel_id, source_channel_type,"
        "  source_direction, source_participant_id, source_provider, source_extra,"
        "  status, visibility, addressed_to, response_visibility, index, chain_depth,"
        "  correlation_id, parent_event_id, idempotency_key, blocked_by,"
        "  metadata, channel_data, created_at, responds_to, delivery_results)"
        " VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,"
        "         $16,$17,$18,$19,$20,$21,$22,$23,$24,$25)",
        event.id,
        event.room_id,
        event.type.value,
        event.content.model_dump(mode="json"),
        event.source.channel_id,
        event.source.channel_type.value,
        event.source.direction.value,
        event.source.participant_id,
        event.source.provider,
        _source_extra(event.source),
        event.status.value,
        event.visibility,
        event.addressed_to,
        event.response_visibility,
        event.index,
        event.chain_depth,
        event.correlation_id,
        event.parent_event_id,
        event.idempotency_key,
        event.blocked_by,
        event.metadata,
        event.channel_data.model_dump(mode="json"),
        event.created_at,
        event.responds_to,
        # An event is committed with the results it brings (RFC §10.5, §14.3).
        event.delivery_results,
    )


# The values the read of a held key sends, in their parameters' order: what
# a refusal of one names in place of the value.
_HELD_KEY_COLUMNS = ("room_id", "source_channel_id", "idempotency_key", "id")

# The read of a key held by another event for a rewrite: of a row its room
# holds, a row it does not hold left to the update, read as gone first.
_HELD_KEY_OF_A_REWRITE = (
    "SELECT 1 FROM events WHERE room_id = $1 AND source_channel_id = $2"
    " AND idempotency_key = $3 AND id <> $4"
    " AND EXISTS (SELECT 1 FROM events WHERE id = $4 AND room_id = $1)"
)

# The read of a key held by another event for an add: of an id the store
# does not hold, a held one left to the insert, a second write of the event
# (:meth:`PostgresStore._a_held_id_as_such`).
_HELD_KEY_OF_AN_ADD = (
    "SELECT 1 FROM events WHERE room_id = $1 AND source_channel_id = $2"
    " AND idempotency_key = $3 AND id <> $4"
    " AND NOT EXISTS (SELECT 1 FROM events WHERE id = $4)"
)


async def _refuse_a_held_key(
    conn: Any, event: RoomEvent, refused: type[Exception], *, room_id: str, read: str
) -> None:
    """Refuse a write of *event*'s row in *room_id* at a key its source
    channel holds there for another event (RFC §13.4), before the row is
    written: Postgres reports the first unique index the row violates, the
    room's index before the key's, where the other stores refuse the key
    first. *read* is :data:`_HELD_KEY_OF_A_REWRITE` or
    :data:`_HELD_KEY_OF_AN_ADD`."""
    if not event.idempotency_key:
        return
    with values_withheld("an event", refused, _HELD_KEY_COLUMNS):
        held = await conn.fetchval(
            read, room_id, event.source.channel_id, event.idempotency_key, event.id
        )
    if held is not None:
        raise key_taken(event)


async def _update_event_row(
    conn: Any, event: RoomEvent, refused: type[Exception], *, room_id: str
) -> bool:
    """Rewrite *event*'s stored row in *room_id* on *conn*, whose caller
    holds that room first (:func:`_hold_room_first`, the order of a commit and
    a deletion); whether a row was written. Shared by ``update_event`` and the
    target a change's commit writes (RFC §14.3). The whole record is written,
    as the other stores write it (RFC §14.1), but its room, which the row
    keeps; an index it moves the event to is held like any other (RFC §8.1),
    the room's sequence moved past it. The stored delivery results stay:
    only ``record_delivery_results`` writes them (RFC §10.3). An index or a
    key another event holds in the room is refused as an insert refuses it
    (:func:`_insert_event`), the key first (:func:`_refuse_a_held_key`). A
    value the driver refuses, an error of *refused*, is raised without it
    (:func:`values_withheld`)."""
    await _refuse_a_held_key(conn, event, refused, room_id=room_id, read=_HELD_KEY_OF_A_REWRITE)
    try:
        with values_withheld("an event", refused, _UPDATE_COLUMNS):
            status = await _execute_update(conn, event, room_id)
    except Exception as exc:
        if _refuses_the_key(exc):
            raise key_taken(event) from exc
        if _refuses_the_index(exc):
            raise index_taken(event) from exc
        raise
    if status == "UPDATE 0":
        return False
    await _observe_event_index(conn, room_id, event.index)
    return True


async def _execute_update(conn: Any, event: RoomEvent, room_id: str) -> str:
    """Run the ``events`` UPDATE of *event*'s whole record in *room_id* on
    *conn*; its status."""
    return await conn.execute(
        "UPDATE events SET type=$2, content=$3, source_channel_id=$4,"
        " source_channel_type=$5, source_direction=$6, source_participant_id=$7,"
        " source_provider=$8, source_extra=$9, status=$10, visibility=$11,"
        " addressed_to=$12, response_visibility=$13, index=$14, chain_depth=$15,"
        " correlation_id=$16, parent_event_id=$17, idempotency_key=$18,"
        " blocked_by=$19, metadata=$20, channel_data=$21, created_at=$22,"
        " responds_to=$23"
        " WHERE id=$1 AND room_id = $24",
        event.id,
        event.type.value,
        event.content.model_dump(mode="json"),
        event.source.channel_id,
        event.source.channel_type.value,
        event.source.direction.value,
        event.source.participant_id,
        event.source.provider,
        _source_extra(event.source),
        event.status.value,
        event.visibility,
        event.addressed_to,
        event.response_visibility,
        event.index,
        event.chain_depth,
        event.correlation_id,
        event.parent_event_id,
        event.idempotency_key,
        event.blocked_by,
        event.metadata,
        event.channel_data.model_dump(mode="json"),
        event.created_at,
        event.responds_to,
        room_id,
    )


# Each record write's columns, named in its query arguments' order, so that
# asyncpg's refusal of an argument names its column, never its value
# (values_withheld): a record's deletes and the read of an identity by an
# address, a sender's, included. A room's row is update_room's and
# update_room_if's.
_WRITE_COLUMNS: dict[str, str] = {
    "create_room": "id organization_id status event_count latest_index metadata timers"
    " agent_response_policy created_at updated_at paused_at closed_at",
    "room_row": "id organization_id status metadata timers agent_response_policy"
    " updated_at closed_at paused_at",
    "patch_room_metadata": "id metadata metadata updated_at",
    "add_participant": "id room_id channel_id display_name role status identification"
    " identity_id external_id joined_at resolved_at resolved_by metadata connected_via"
    " candidates",
    "update_participant": "room_id id channel_id display_name role status identification"
    " identity_id external_id resolved_at resolved_by metadata connected_via candidates",
    "add_binding": "channel_id room_id channel_type category direction access muted"
    " output_muted visibility participant_id last_read_index attached_at capabilities"
    " metadata rate_limit retry_policy is_group",
    "update_binding": "room_id channel_id channel_type category direction access muted"
    " output_muted visibility participant_id last_read_index capabilities metadata"
    " rate_limit retry_policy is_group",
    "create_identity": "id organization_id display_name email phone channel_addresses"
    " external_id external_ids metadata",
    "put_verification": "identity_id organization_id status data",
    "create_verification_request": "id identity_id organization_id status data",
    "update_verification_request": "id status data",
    "add_task": "id room_id title description assigned_to status created_at metadata",
    "update_task": "id title description assigned_to status metadata",
    "add_observation": "id room_id channel_id content category confidence created_at metadata",
    "delete_room": "id",
    "delete_participant": "room_id id",
    "remove_binding": "room_id channel_id",
    "mark_read": "room_id channel_id event_id",
    "mark_all_read": "room_id channel_id",
    "resolve_identity": "channel_type address organization_id",
}


async def _insert_participant(conn: Any, participant: Participant) -> None:
    """Write *participant*'s row on *conn*, refusing an id its room has."""
    status = await conn.execute(
        "INSERT INTO participants"
        " (id, room_id, channel_id, display_name, role, status,"
        "  identification, identity_id, external_id, joined_at,"
        "  resolved_at, resolved_by, metadata, connected_via, candidates)"
        " VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15)"
        " ON CONFLICT (room_id, id) DO NOTHING",
        participant.id,
        participant.room_id,
        participant.channel_id,
        participant.display_name,
        participant.role.value,
        participant.status.value,
        participant.identification.value,
        participant.identity_id,
        participant.external_id,
        participant.joined_at,
        participant.resolved_at,
        participant.resolved_by,
        participant.metadata,
        participant.connected_via,
        participant.candidates,
    )
    if status == "INSERT 0 0":
        raise participant_exists(participant)


async def _mark_edits_deleted(conn: Any, room_id: str, target_id: str) -> None:
    """Mark every edit of *target_id* deleted, on *conn*'s transaction: an
    edit holds a version of the deleted text (RFC §10.3)."""
    await conn.execute(
        "UPDATE events SET metadata = metadata || '{\"deleted\": true}'::jsonb"
        " WHERE room_id = $1 AND content->>'type' = 'edit'"
        " AND content->>'target_event_id' = $2",
        room_id,
        target_id,
    )


async def _write_room_row(conn: Any, room: Room) -> Room:
    """Write *room*'s row on *conn*.

    delivered_index, event_count and latest_index are store-managed
    (advance_delivered_index, commit_event): their columns are not part of
    this write, so a stale copy cannot rewind them, and the room returned
    carries the stored values.
    """
    stored = await conn.fetchrow(
        "UPDATE rooms SET organization_id=$2, status=$3, metadata=$4, timers=$5,"
        " agent_response_policy=$6, updated_at=$7, closed_at=$8, paused_at=$9"
        " WHERE id=$1 RETURNING delivered_index, event_count, latest_index",
        room.id,
        room.organization_id,
        room.status.value,
        room.metadata,
        room.timers.model_dump(mode="json"),
        room.agent_response_policy.value,
        room.updated_at,
        room.closed_at,
        room.paused_at,
    )
    if stored is None:
        raise RoomNotFoundError(room.id)
    return room.model_copy(
        update={
            "delivered_index": stored["delivered_index"],
            "event_count": stored["event_count"],
            "latest_index": stored["latest_index"],
        }
    )


async def _hold_room_first(conn: Any, room_id: str) -> bool:
    """Take the room's row before its events, the order of its deletion and of a commit;
    whether the room is there to hold.

    A deletion holds the room, then takes its events in the order it finds them, and a
    message edited twice sits after its first edit: a write of a message and its edits
    holding them first would wait on what the deletion holds, and the deletion on them,
    and the server kills one. ``FOR NO KEY UPDATE``, as :func:`_write_sequence`.
    """
    held = await conn.fetchval("SELECT 1 FROM rooms WHERE id = $1 FOR NO KEY UPDATE", room_id)
    return held is not None


# Writes of a room's sequence that take the room's row first, in the same statement
# (see _write_sequence): a reservation of the next index, and an index given seen.
_RESERVE_THROUGH_THE_ROOM = (
    "WITH held AS MATERIALIZED (SELECT id FROM rooms WHERE id = $1 FOR NO KEY UPDATE)"
    " INSERT INTO event_sequences(room_id, next_index) SELECT id, $2::integer FROM held"
    " ON CONFLICT(room_id) DO UPDATE SET next_index = event_sequences.next_index + 1"
    " RETURNING next_index"
)
_OBSERVE_THROUGH_THE_ROOM = (
    "WITH held AS MATERIALIZED (SELECT id FROM rooms WHERE id = $1 FOR NO KEY UPDATE)"
    " INSERT INTO event_sequences(room_id, next_index) SELECT id, $2::integer FROM held"
    " ON CONFLICT(room_id) DO UPDATE"
    " SET next_index = GREATEST(event_sequences.next_index, EXCLUDED.next_index)"
    " RETURNING next_index"
)


# A missing room's refusal, the foreign key's, that takes no sequence of a room it finds
# and holds that room instead (see _write_sequence).
_REFUSE_UNLESS_THE_ROOM_IS_HELD = (
    "WITH held AS MATERIALIZED (SELECT id FROM rooms WHERE id = $1 FOR NO KEY UPDATE)"
    " INSERT INTO event_sequences(room_id, next_index)"
    " SELECT $1, $2::integer WHERE NOT EXISTS (SELECT 1 FROM held)"
    " ON CONFLICT(room_id) DO NOTHING RETURNING next_index"
)


async def _write_sequence(conn: Any, statement: str, room_id: str, first: int) -> int:
    """Write a room's sequence by *statement*, the room's row taken first in the same
    statement, the order of a commit; the mark it now stands at.

    The event's foreign key would otherwise take the room after, and a commit holding it
    would wait on the sequence this write holds, while this write waits on the room: the
    server kills one of them. In one statement, as a hold of its own could find no row,
    the room being deleted, and its id come back with a sequence by the next: that one
    would be taken with nothing held. ``FOR NO KEY UPDATE``, not the key share the
    foreign key needs: adds would share that one past a waiting ``FOR UPDATE``, which a
    stream of them would starve.

    A room not there to hold leaves the sequence alone, and its refusal stays the foreign
    key's, by a second statement that holds the room it finds instead: then the next pass
    takes the sequence. Left open: a room committed after that statement's snapshot, which
    its foreign key reads, as the room's id is created again under the write, with no
    sequence yet: that sequence is taken before the room, and among the writes on the
    new room the server kills one: this one, a commit holding the room, or a deletion
    waiting on it (RMK-1394, kept so in HITL d49b8b14). Another pass needs another
    session's deletion, creation and write in between.
    """
    while True:
        row = await conn.fetchrow(statement, room_id, first)
        if row is None:
            row = await conn.fetchrow(_REFUSE_UNLESS_THE_ROOM_IS_HELD, room_id, first)
        if row is not None:
            return int(row["next_index"])


async def _reserve_event_index(conn: Any, room_id: str) -> int:
    """Atomically reserve and return a room's next monotonic event index."""
    return await _write_sequence(conn, _RESERVE_THROUGH_THE_ROOM, room_id, 1) - 1


async def _observe_event_index(conn: Any, room_id: str, event_index: int) -> None:
    """Keep automatic assignment ahead of caller-supplied event indexes."""
    await _write_sequence(conn, _OBSERVE_THROUGH_THE_ROOM, room_id, event_index + 1)


def _room_filter(params: list[Any], room_filter: RoomFilter | None) -> str:
    """The conditions narrowing a routing lookup joined on ``rooms r`` to the
    statuses and the organization *room_filter* names (RFC §10.4, §14.1,
    §17.2); their values are appended to *params*, numbered after those
    already there."""
    clause = ""
    if room_filter is None:
        return clause
    if room_filter.statuses is not None:
        params.append([status.value for status in room_filter.statuses])
        clause += f" AND r.status = ANY(${len(params)}::text[])"
    if room_filter.organization_id is not None:
        params.append(room_filter.organization_id)
        clause += f" AND r.organization_id = ${len(params)}"
    return clause


async def _locked_addresses(
    conn: Any, identity_id: str, organization_id: str | None
) -> dict[str, list[str]]:
    """The addresses of the identity an address is linked to or unlinked
    from, its row locked for the transaction.

    An organization links its own identities only (RFC §5.6), as
    ``store.base.link_target`` refuses for the other stores: an unknown
    identity, or one of another organization, is not found.
    """
    row = await conn.fetchrow(
        "SELECT * FROM identities WHERE id = $1 FOR UPDATE",
        identity_id,
    )
    if row is None or (row["organization_id"] or "") != (organization_id or ""):
        raise IdentityNotFoundError(f"Identity {identity_id} not found")
    # A row the model cannot read is refused, the id alone, as SQLiteStore refuses it;
    # to a caller naming an organization, as not found, as SQLiteStore answers it
    # (HITL 7cb63f4f): the column above already refused another organization's.
    try:
        return _row_to_identity(row).channel_addresses
    except ValueError:
        if not organization_id:
            raise
    # Raised outside the handler: the store's error is not even its context.
    raise IdentityNotFoundError(f"Identity {identity_id} not found")


async def _file_address(
    conn: Any, channel_type: str, address: str, identity_id: str, organization_id: str
) -> None:
    """File *address* under *identity_id*, refusing one another identity of
    the organization holds (RFC §5.6).

    The first statement decides who waits, so two concurrent links of one address
    cannot both win: the second waits on the first's row and reads its holder back.
    The no-op update on a conflict is what makes ``RETURNING`` give that holder.
    """
    holder = await conn.fetchval(
        "INSERT INTO identity_addresses (channel_type, address, identity_id, organization_id)"
        " VALUES ($1, $2, $3, $4)"
        " ON CONFLICT (channel_type, address, organization_id)"
        " DO UPDATE SET identity_id = identity_addresses.identity_id"
        " RETURNING identity_id",
        channel_type,
        address,
        identity_id,
        organization_id,
    )
    if holder != identity_id:
        await _take_a_row_no_read_serves(
            conn, channel_type, address, identity_id, organization_id, holder
        )


async def _take_a_row_no_read_serves(
    conn: Any,
    channel_type: str,
    address: str,
    identity_id: str,
    organization_id: str,
    holder: str,
) -> None:
    """Take the row *holder* holds, locked by the filing, if no read serves it: its
    holder is of another organization, which only an older release wrote. Else refuse.

    The holder's organization is read by a statement of its own, which sees an
    identity that committed while the filing waited on its row: a subquery of the
    filing would miss it, and the second link would win too.
    """
    held_in = await conn.fetchval(
        "SELECT COALESCE(organization_id, '') FROM identities WHERE id = $1", holder
    )
    if held_in == organization_id:
        raise address_linked(channel_type)
    await conn.execute(
        "UPDATE identity_addresses SET identity_id = $4"
        " WHERE channel_type = $1 AND address = $2 AND organization_id = $3",
        channel_type,
        address,
        organization_id,
        identity_id,
    )


class PostgresSchemaError(RuntimeError):
    """Raised when the database schema needs an explicit, opt-in migration.

    ``PostgresStore.init()`` never mutates a v1 schema on its own — it
    raises this instead, so a routine connect can never destroy data.
    """


def _jsonb(value: Any) -> Any:
    """A JSONB column's value as Python: the codec decodes it, a raw string is parsed."""
    return json.loads(value) if isinstance(value, str) else value


class PostgresStore(ConversationStore):
    """PostgreSQL-backed conversation store using asyncpg.

    Uses a fully relational schema with indexed columns for all
    frequently queried fields. JSONB is used only for flexible/extensible
    data (metadata, content, capabilities).

    Args:
        dsn: The connection string, given to asyncpg; ``None`` takes the connection
            from the ``PG*`` environment variables, ``PGPASSWORD`` included, and
            what they leave out from asyncpg's defaults (a local socket,
            ``~/.pgpass``, the user's name), as asyncpg reads them (HITL 78cd4240).
        pool: An asyncpg pool of the caller's, which stays theirs.
    """

    records_delivery_results_alone = True

    def __init__(
        self,
        dsn: str | None = None,
        pool: Any = None,
    ) -> None:
        try:
            import asyncpg as _asyncpg
        except ImportError as exc:
            raise ImportError(
                "asyncpg is required for PostgresStore. "
                "Install it with: pip install roomkit[postgres]"
            ) from exc
        self._asyncpg = _asyncpg
        self._dsn = dsn
        self._pool = pool
        self._owns_pool = pool is None

    @staticmethod
    def event_from_row(row: Any) -> RoomEvent:
        """The :class:`RoomEvent` a row of the ``events`` table stores.

        For a host that reads events with a query of its own (a page filtered
        by a rule the store does not know) and reads them as the store would.
        The row carries every column of ``events``; columns beyond them, an
        alias or a joined value, are ignored.
        """
        return _row_to_event(row)

    async def get_voice_delivery(self, room_id: str, key_hash: str) -> VoiceDeliveryRecord | None:
        with self._values_withheld("a voice delivery"):
            async with self._acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT * FROM voice_deliveries WHERE room_id = $1 AND key_hash = $2",
                    room_id,
                    key_hash,
                )
            return _row_to_voice_delivery(row) if row is not None else None

    async def claim_voice_delivery(self, record: VoiceDeliveryRecord) -> VoiceDeliveryRecord:
        with self._values_withheld("a voice delivery"):
            record = json_formed_record(record)
            if record.outcome is not None:
                raise ValueError("A new claim must have no outcome")
            async with self._acquire() as conn, conn.transaction():
                # Checked, and the room held against deletion until the commit, so
                # a missing room is the ValueError the other stores raise rather
                # than the foreign key's violation.
                held = await conn.fetchval(
                    "SELECT 1 FROM rooms WHERE id = $1 FOR KEY SHARE", record.room_id
                )
                if held is None:
                    raise ValueError("Room does not exist")
                await conn.execute(
                    "INSERT INTO voice_deliveries "
                    "(room_id, key_hash, channel_id, session_id, idempotency_key, content_hash, "
                    "attempt_id, created_at) VALUES ($1,$2,$3,$4,$5,$6,$7,$8) "
                    "ON CONFLICT (room_id, key_hash) DO NOTHING",
                    record.room_id,
                    record.key_hash,
                    record.channel_id,
                    record.session_id,
                    record.idempotency_key,
                    record.content_hash,
                    record.attempt_id,
                    record.created_at,
                )
                row = await conn.fetchrow(
                    "SELECT * FROM voice_deliveries WHERE room_id = $1 AND key_hash = $2"
                    " FOR UPDATE",
                    record.room_id,
                    record.key_hash,
                )
                if row is None:
                    raise RuntimeError("Voice delivery reservation disappeared")
                current = _row_to_voice_delivery(row)
                if current.retryable and current.content_hash == record.content_hash:
                    await conn.execute(
                        "UPDATE voice_deliveries SET attempt_id = $3, created_at = $4,"
                        " outcome = NULL "
                        "WHERE room_id = $1 AND key_hash = $2",
                        record.room_id,
                        record.key_hash,
                        record.attempt_id,
                        record.created_at,
                    )
                    return record.model_copy(deep=True)
                return current

    async def complete_voice_delivery(self, record: VoiceDeliveryRecord) -> bool:
        with self._values_withheld("a voice delivery"):
            if record.outcome is None:
                raise ValueError("Completion requires an outcome")
            # Its outcome alone is written, its inbound result left out.
            refuse_unkept(
                "a voice delivery",
                outcome=record.outcome.model_copy(update={"inbound": None}),
            )
            async with self._acquire() as conn, conn.transaction():
                row = await conn.fetchrow(
                    "SELECT * FROM voice_deliveries WHERE room_id = $1 AND key_hash = $2"
                    " FOR UPDATE",
                    record.room_id,
                    record.key_hash,
                )
                if row is None:
                    return False
                current = _row_to_voice_delivery(row)
                if current.attempt_id != record.attempt_id:
                    return False
                if current.outcome is not None:
                    return current.outcome == record.outcome
                tag = await conn.execute(
                    "UPDATE voice_deliveries SET outcome = $4::jsonb "
                    "WHERE room_id = $1 AND key_hash = $2 AND attempt_id = $3 AND outcome IS NULL",
                    record.room_id,
                    record.key_hash,
                    record.attempt_id,
                    record.outcome.model_dump(mode="json"),
                )
                return tag == "UPDATE 1"

    _acquire_timeout: float = 5.0
    _close_timeout: float = 1.0

    def _ensure_pool(self) -> Any:
        """Return the pool or raise if not initialized."""
        if self._pool is None:
            raise RuntimeError("PostgresStore.init() must be called before use")
        return self._pool

    def _bound(self) -> Any | None:
        """The connection :meth:`connection` bound for this store, if any."""
        bound = _bound_connection.get()
        return bound[1] if bound is not None and bound[0] is self else None

    def _acquire(self) -> Any:
        """The connection this store's queries run on.

        A checkout from the pool, unless :meth:`connection` bound one to the
        current context — then that one, lent for the call and NOT released
        back to the pool here; the block that bound it releases it.
        """
        bound = self._bound()
        if bound is not None:
            return _lend(bound)
        return self._ensure_pool().acquire(timeout=self._acquire_timeout)

    @asynccontextmanager
    async def _a_held_id_as_such(self, event_id: str) -> AsyncGenerator[None, None]:
        """Around the transaction of an event's insert: a key or an index
        refused for an event whose id the store holds is a second write of
        that event, which stays the driver's refusal of the id (RFC §14.3).
        Postgres reports the first unique index it checks, in index order,
        which a reindex or a restore changes: whether the id is held is read
        once the transaction rolled back."""
        try:
            yield
        except (IdempotencyKeyTakenError, EventIndexTakenError) as taken:
            driver = taken.__cause__
            async with self._acquire() as conn:
                held = await conn.fetchval("SELECT 1 FROM events WHERE id = $1", event_id)
            if held is not None and driver is not None:
                raise driver from None
            raise

    @asynccontextmanager
    async def connection(self) -> AsyncGenerator[None, None]:
        """Run this block's queries on ONE pooled connection.

        Implements :meth:`ConversationStore.connection` — read its contract
        before using it, in particular that the block takes store calls only,
        sequentially. Every query in ``PostgresStore`` goes through
        :meth:`_acquire`, so binding there covers them all without any of them
        knowing about it.

        One checkout for the whole block instead of one per call, and asyncpg
        emits its connection reset once instead of once per call.
        """
        if self._bound() is not None:
            # Reentrant: the outer block owns the connection and releases it.
            yield
            return
        async with self._ensure_pool().acquire(timeout=self._acquire_timeout) as conn:
            token = _bound_connection.set((self, conn))
            try:
                yield
            finally:
                _bound_connection.reset(token)

    @contextmanager
    def _room_reference(self, room_id: str) -> Generator[None, None, None]:
        """Translate the room foreign key on inserts into its child tables."""
        try:
            yield
        except self._asyncpg.ForeignKeyViolationError as exc:
            raise RoomNotFoundError(room_id) from exc

    def _values_withheld(
        self, what: str, write: str | None = None
    ) -> AbstractContextManager[None]:
        """A write, a delete or a read of *what*, a record, whose refusal by
        asyncpg of one of its values, on the client or the server, is raised
        without the value, naming the column of *write*'s argument it refused
        when *write* is given (``_WRITE_COLUMNS``, :func:`values_withheld`,
        RMK-2542). Inside the query span, so that the span ends on the
        refusal, not on the driver's error."""
        columns = _WRITE_COLUMNS[write].split() if write is not None else None
        return values_withheld(what, self._asyncpg.DataError, columns)

    @contextmanager
    def _query_span(self, operation: str, table: str) -> Generator[str, None, None]:
        """Context manager for STORE_QUERY telemetry spans."""
        from roomkit.telemetry.base import Attr, SpanKind, span_error
        from roomkit.telemetry.context import get_current_span
        from roomkit.telemetry.noop import NoopTelemetryProvider

        telemetry = getattr(self, "_telemetry", None) or NoopTelemetryProvider()
        span_id = telemetry.start_span(
            SpanKind.STORE_QUERY,
            f"store.{operation}",
            parent_id=get_current_span(),
            attributes={
                Attr.STORE_OPERATION: operation,
                Attr.STORE_TABLE: table,
            },
        )
        try:
            yield span_id
            telemetry.end_span(span_id)
        except Exception as exc:
            telemetry.end_span(span_id, status="error", error_message=span_error(telemetry, exc))
            raise

    @staticmethod
    async def _init_connection(conn: Any) -> None:
        """Register JSONB codec so dicts are auto-serialized on write."""
        await conn.set_type_codec(
            "jsonb",
            encoder=json.dumps,
            decoder=json.loads,
            schema="pg_catalog",
        )

    async def init(self, min_size: int = 2, max_size: int = 10) -> None:
        """Create the connection pool (if needed) and ensure the schema exists.

        Runs only additive, idempotent schema maintenance: DDL such as
        ``CREATE TABLE IF NOT EXISTS`` plus bounded repairs for columns added
        by newer versions. It never drops a table, so calling ``init()`` after a
        library upgrade destroys no data but, once, address rows no read serves: one
        whose organization holds the address, or whose identity no longer declares
        it (RFC §17.2).

        Serialized across processes by the same advisory lock :meth:`migrate`
        takes, acquired as the first statement of the one transaction that
        runs the DDL. Idempotent DDL is not the same as *concurrent* DDL —
        two workers resolving ``IF NOT EXISTS`` against the same missing
        object would each try to create it and the loser would raise — so the
        lock makes them run one after the other: the second worker blocks
        until the first commits, then finds every object already present and
        does nothing. A deploy that restarts a whole fleet at once is exactly
        the case this covers.

        If a v1 (JSONB-blob) schema is detected, ``init()`` refuses to
        touch it and raises :class:`PostgresSchemaError`. Back up your data,
        then run the explicit :meth:`migrate` to move v1 → v2.

        Every table, column and index it looks up, and every index it drops,
        is the one of the schema the session writes to (``current_schema()``),
        as are :meth:`migrate`'s drops and the indexes
        :meth:`dedupe_event_indices` and :meth:`drop_legacy_parent_index`
        read and drop: two deployments may share a database, one schema
        each, and through ``search_path`` a namesake of the other's would be
        read for ours, or dropped.
        """
        if self._pool is None:
            self._pool = await self._asyncpg.create_pool(
                self._dsn,
                min_size=min_size,
                max_size=max_size,
                init=self._init_connection,
            )
        async with self._acquire() as conn, conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock($1)", _MIGRATION_LOCK_KEY)
            if await conn.fetchval(V1_DETECT):
                raise PostgresSchemaError(
                    "Legacy v1 (JSONB-blob) schema detected. init() will not "
                    "modify it — that migration drops every table (data loss). "
                    "Back up your database, then run "
                    "PostgresStore.migrate(dry_run=False, confirm=True)."
                )
            await conn.execute(SCHEMA)
            # Surface the degraded state in the app's logs: if the events index
            # could not be made UNIQUE (pre-existing duplicate (room_id, index)
            # rows), multi-process index safety is not enforced.
            unique = await conn.fetchval(_INDEX_UNIQUE, "idx_events_room_index")
            if unique is False:
                logger.warning(
                    "idx_events_room_index is not UNIQUE — duplicate (room_id, index) "
                    "rows exist, so multi-process event-index safety is NOT enforced. "
                    "Deduplicate the events table, then recreate the index UNIQUE."
                )

    async def migrate(self, *, dry_run: bool = True, confirm: bool = False) -> dict[str, Any]:
        """Explicit, opt-in schema migration. **Never runs automatically.**

        The only path that performs the destructive v1 → v2 migration, which
        DROPs every RoomKit table (irreversible data loss). Serialized across
        processes with a PostgreSQL advisory lock.

        Args:
            dry_run: When ``True`` (the default) nothing is executed — the
                returned report says what *would* happen. Set ``False`` to run.
            confirm: Required together with ``dry_run=False`` to run the
                destructive drop. It is your acknowledgement that you have a
                backup; without it the call raises rather than deleting data.

        Returns:
            A report ``{"detected_version", "action", "dropped_tables"}`` where
            ``action`` is one of ``"noop"`` (already v2), ``"dry_run"``, or
            ``"migrated"``.

        Raises:
            PostgresSchemaError: on ``dry_run=False`` without ``confirm=True``.
        """
        async with self._acquire() as conn, conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock($1)", _MIGRATION_LOCK_KEY)
            if not await conn.fetchval(V1_DETECT):
                await conn.execute(SCHEMA)
                return {"detected_version": 2, "action": "noop", "dropped_tables": []}
            if dry_run:
                return {
                    "detected_version": 1,
                    "action": "dry_run",
                    "dropped_tables": list(V1_TABLES),
                }
            if not confirm:
                raise PostgresSchemaError(
                    "v1 schema detected. Migrating to v2 DROPs all tables "
                    f"({', '.join(V1_TABLES)}) — irreversible data loss. Take a "
                    "backup, then call migrate(dry_run=False, confirm=True)."
                )
            logger.warning(
                "Running DESTRUCTIVE v1->v2 migration: dropping tables %s",
                V1_TABLES,
            )
            await conn.execute(V1_TO_V2_DROP)
            await conn.execute(SCHEMA)
            return {
                "detected_version": 1,
                "action": "migrated",
                "dropped_tables": list(V1_TABLES),
            }

    @staticmethod
    async def _events_index_is_unique(conn: Any) -> bool:
        return await conn.fetchval(_INDEX_UNIQUE, "idx_events_room_index") is True

    async def dedupe_event_indices(self, *, dry_run: bool = True) -> dict[str, Any]:
        """Repair duplicate event indices, then enforce UNIQUE(room_id, index).

        A pre-fix release could assign the same index to two events in a room
        under concurrency (RFC §8.1). This renumbers each affected room's events
        to a unique, sequential ``0..N-1`` ordered by ``(index, created_at, id)``,
        reconciles the room counters, and (re)creates ``idx_events_room_index``
        as UNIQUE — all in one transaction.

        Renumbering **shifts** indices, so read markers (``last_read_index`` /
        ``read_markers.event_index``) may be off afterwards. Run it in a
        maintenance window, on a backup first.

        Args:
            dry_run: When ``True`` (the default) nothing is changed — the report
                only counts what would be repaired.

        Returns:
            ``{"action", "duplicate_rows", "affected_rooms", "now_unique"}``
            where ``action`` is ``"dry_run"``, ``"noop"`` (already clean), or
            ``"repaired"``.
        """
        async with self._acquire() as conn, conn.transaction():
            affected = await conn.fetch(
                "SELECT room_id, count(*) - count(DISTINCT index) AS extra "
                "FROM events GROUP BY room_id HAVING count(*) <> count(DISTINCT index)"
            )
            affected_rooms = [r["room_id"] for r in affected]
            duplicate_rows = sum(r["extra"] for r in affected)
            already_unique = await self._events_index_is_unique(conn)
            report: dict[str, Any] = {
                "duplicate_rows": duplicate_rows,
                "affected_rooms": len(affected_rooms),
                "now_unique": already_unique,
            }
            if dry_run:
                report["action"] = "dry_run"
                return report
            if not affected_rooms and already_unique:
                report["action"] = "noop"
                return report

            if affected_rooms:
                # Before the events: a commit with a target holds its room, then that
                # event, and this writes the room's counters below.
                await conn.execute(
                    "SELECT 1 FROM rooms WHERE id = ANY($1::text[]) ORDER BY id FOR NO KEY UPDATE",
                    affected_rooms,
                )
                await conn.execute(
                    "WITH renum AS ("
                    "  SELECT id, row_number() OVER "
                    "    (PARTITION BY room_id ORDER BY index, created_at, id) - 1 AS new_index"
                    "  FROM events WHERE room_id = ANY($1::text[]))"
                    " UPDATE events e SET index = r.new_index FROM renum r"
                    " WHERE e.id = r.id AND e.index <> r.new_index",
                    affected_rooms,
                )
                await conn.execute(
                    "UPDATE rooms rm SET latest_index = s.mx, event_count = s.cnt "
                    "FROM (SELECT room_id, max(index) AS mx, count(*) AS cnt FROM events "
                    "      WHERE room_id = ANY($1::text[]) GROUP BY room_id) s "
                    "WHERE rm.id = s.room_id",
                    affected_rooms,
                )
            if not already_unique:
                await conn.execute(_drop_own_index("idx_events_room_index"))
                await conn.execute(
                    "CREATE UNIQUE INDEX idx_events_room_index ON events(room_id, index)"
                )
            report["action"] = "repaired"
            report["now_unique"] = True
            return report

    async def drop_legacy_parent_index(self, *, dry_run: bool = True) -> dict[str, Any]:
        """Drop the pre-composite single-column ``idx_events_parent``.

        ``idx_events_parent_index`` on ``(parent_event_id, index)`` — created
        additively by :meth:`init` — supersedes it: the leading column still
        serves plain ``parent_event_id`` lookups while the second lets thread
        pagination read the page pre-sorted. :meth:`init` is additive and never
        drops, so this opt-in call removes the now-redundant single-column index
        on databases that predate the composite. Idempotent — a no-op once gone.

        Args:
            dry_run: When ``True`` (the default) nothing is changed; the report
                only says whether the legacy index is still present.

        Returns:
            ``{"action"}`` — ``"dry_run"``, ``"noop"`` (already gone), or
            ``"dropped"``.
        """
        async with self._acquire() as conn:
            present = await conn.fetchval(_INDEX_DEF, "idx_events_parent")
            if not present:
                return {"action": "noop"}
            if dry_run:
                return {"action": "dry_run"}
            await conn.execute(_drop_own_index("idx_events_parent"))
            return {"action": "dropped"}

    async def close(self) -> None:
        """Release the connection pool if we own it, once its connections
        are back."""
        if self._pool is not None and self._owns_pool:
            await self._pool.close()
            self._pool = None

    async def _close_bounded(self) -> None:
        """:meth:`close` as the kit's close runs it (RFC §12.10.4): the
        connections still in use get ``_close_timeout`` seconds to come
        back, then are terminated. A pool handed in stays its owner's."""
        if self._pool is not None and self._owns_pool:
            pool, self._pool = self._pool, None
            await close_own_pool(pool, self._close_timeout, "PostgresStore")

    async def __aenter__(self) -> PostgresStore:
        await self.init()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    # ── Room operations ──────────────────────────────────────────

    async def create_room(self, room: Room) -> Room:
        room = json_formed_record(room)
        with (
            self._query_span("create_room", "rooms"),
            self._values_withheld("a room", "create_room"),
        ):
            async with self._acquire() as conn:
                # Never replaced: the room an id names is created once (§14.3).
                created = await conn.execute(
                    "INSERT INTO rooms "
                    "(id, organization_id, status, event_count, latest_index,"
                    " metadata, timers, agent_response_policy,"
                    " created_at, updated_at, paused_at, closed_at)"
                    " VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)"
                    " ON CONFLICT (id) DO NOTHING",
                    room.id,
                    room.organization_id,
                    room.status.value,
                    room.event_count,
                    room.latest_index,
                    room.metadata,
                    room.timers.model_dump(mode="json"),
                    room.agent_response_policy.value,
                    room.created_at,
                    room.updated_at,
                    room.paused_at,
                    room.closed_at,
                )
        if created == "INSERT 0 0":
            raise room_taken(room.id)
        return room

    async def get_room(self, room_id: str) -> Room | None:
        with (
            self._query_span("get_room", "rooms"),
            self._values_withheld("a room"),
        ):
            async with self._acquire() as conn:
                row = await conn.fetchrow("SELECT * FROM rooms WHERE id = $1", room_id)
        if row is None:
            return None
        return _row_to_room(row)

    async def update_room(self, room: Room) -> Room:
        room = json_formed_record(room)
        with (
            self._query_span("update_room", "rooms"),
            self._values_withheld("a room", "room_row"),
        ):
            async with self._acquire() as conn:
                return await _write_room_row(conn, room)

    async def update_room_if(
        self,
        room: Room,
        *,
        status: RoomStatus,
        paused_at: datetime | None,
        last_activity_at: datetime | None,
    ) -> Room | None:
        """Atomic compare-and-set: the room's row held ``FOR UPDATE`` from the
        comparison to the write, as :meth:`commit_event` holds it, so no
        commit of any process lands in between (RFC §5.1)."""
        room = json_formed_record(room)
        with (
            self._query_span("update_room_if", "rooms"),
            self._values_withheld("a room", "room_row"),
        ):
            async with self._acquire() as conn, conn.transaction():
                row = await conn.fetchrow("SELECT * FROM rooms WHERE id = $1 FOR UPDATE", room.id)
                if row is None or not room_holds(
                    _row_to_room(row), status, paused_at, last_activity_at
                ):
                    return None
                return await _write_room_row(conn, room)

    async def room_exists(self, room_id: str) -> bool:
        """Existence, not the row — routing asks this per message."""
        with (
            self._query_span("room_exists", "rooms"),
            self._values_withheld("a room"),
        ):
            async with self._acquire() as conn:
                found = await conn.fetchval("SELECT 1 FROM rooms WHERE id = $1", room_id)
        return found is not None

    async def binding_exists(self, room_id: str, channel_id: str) -> bool:
        """Existence, not the row — routing asks this per message."""
        with (
            self._query_span("binding_exists", "bindings"),
            self._values_withheld("a binding"),
        ):
            async with self._acquire() as conn:
                found = await conn.fetchval(
                    "SELECT 1 FROM bindings WHERE room_id = $1 AND channel_id = $2",
                    room_id,
                    channel_id,
                )
        return found is not None

    async def get_delivered_index(self, room_id: str) -> int:
        """One column, not the whole room.

        The lane reads this twice per event — once outside the claim to check
        whether it is its turn, once under it. Through get_room() that is two
        full-row SELECTs and two Room models rebuilt per event, JSONB metadata
        and timers decoded and validated, all to reach a single integer.
        """
        with (
            self._query_span("get_delivered_index", "rooms"),
            self._values_withheld("a room"),
        ):
            async with self._acquire() as conn:
                value = await conn.fetchval(
                    "SELECT delivered_index FROM rooms WHERE id = $1", room_id
                )
        return -1 if value is None else int(value)

    async def advance_delivered_index(
        self, room_id: str, index: int, *, force: bool = False
    ) -> bool:
        """Atomic CAS on the delivery-lane cursor (RFC §10.1 step 14).

        ``delivered_index`` is deliberately absent from :meth:`update_room`'s
        column list — only this conditional write moves it, so a stale Room
        copy can never rewind the lane.
        """
        with (
            self._query_span("advance_delivered_index", "rooms"),
            self._values_withheld("a room"),
        ):
            async with self._acquire() as conn:
                if force:
                    tag = await conn.execute(
                        "UPDATE rooms SET delivered_index=$2 WHERE id=$1 AND delivered_index < $2",
                        room_id,
                        index,
                    )
                else:
                    tag = await conn.execute(
                        "UPDATE rooms SET delivered_index=$2"
                        " WHERE id=$1 AND delivered_index = $2 - 1",
                        room_id,
                        index,
                    )
        return bool(tag == "UPDATE 1")

    async def get_private_state(self, room_id: str, key: str) -> dict[str, Any] | None:
        with (
            self._query_span("get_private_state", "private_state"),
            self._values_withheld("a room's private state"),
        ):
            async with self._acquire() as conn:
                value = await conn.fetchval(
                    "SELECT value FROM private_state WHERE room_id = $1 AND key = $2",
                    room_id,
                    key,
                )
        return value if isinstance(value, dict) else None

    async def set_private_state(
        self, room_id: str, key: str, value: dict[str, Any] | None
    ) -> None:
        """One statement: the value written beside the room, or the key
        removed, and the copy the room's metadata may still hold removed."""
        refuse_unkept("a room's private state", room_id=room_id, key=key)
        if value is not None:
            value = json_formed_private_state(value)
        with (
            self._query_span("set_private_state", "private_state"),
            self._values_withheld("a room's private state"),
        ):
            async with self._acquire() as conn:
                if value is None:
                    await conn.execute(_DROP_PRIVATE_STATE, room_id, key)
                else:
                    await conn.execute(_SET_PRIVATE_STATE, room_id, key, value)

    async def patch_room_metadata(
        self,
        room_id: str,
        patch: dict[str, Any],
        *,
        unset: Sequence[str] = (),
    ) -> Room | None:
        """Atomic override: one partial UPDATE, no read-modify-write.

        ``(metadata - unset) || patch`` runs inside the row update itself, so
        concurrent patches merge instead of clobbering and the counters
        maintained by ``commit_event`` are never touched.
        """
        patch = json_formed_room_metadata(patch)
        with (
            self._query_span("patch_room_metadata", "rooms"),
            self._values_withheld("a room", "patch_room_metadata"),
        ):
            async with self._acquire() as conn:
                row = await conn.fetchrow(
                    "UPDATE rooms SET"
                    " metadata = (metadata - $2::text[]) || $3::jsonb,"
                    " updated_at = $4"
                    " WHERE id = $1 RETURNING *",
                    room_id,
                    list(unset),
                    # Pass the dict directly — the registered jsonb codec
                    # encodes it; json.dumps() here would double-encode.
                    patch,
                    datetime.now(UTC),
                )
        if row is None:
            return None
        return _row_to_room(row)

    async def delete_room(self, room_id: str) -> bool:
        with (
            self._query_span("delete_room", "rooms"),
            self._values_withheld("a room", "delete_room"),
        ):
            async with self._acquire() as conn:
                tag = await conn.execute("DELETE FROM rooms WHERE id = $1", room_id)
        return bool(tag == "DELETE 1")

    async def list_rooms(self, offset: int = 0, limit: int = 50) -> list[Room]:
        refuse_negative(limit=limit, offset=offset)
        # Room ids break ties byte by byte (COLLATE "C"), as the other stores
        # compare them, whatever collation the database was created with.
        with (
            self._query_span("list_rooms", "rooms"),
            self._values_withheld("a room"),
        ):
            async with self._acquire() as conn:
                rows = await conn.fetch(
                    'SELECT * FROM rooms ORDER BY created_at, id COLLATE "C" LIMIT $1 OFFSET $2',
                    limit,
                    offset,
                )
        return [_row_to_room(r) for r in rows]

    async def find_rooms(
        self,
        organization_id: str | None = None,
        status: str | None = None,
        metadata_filter: dict[str, Any] | None = None,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Room]:
        refuse_negative(limit=limit, offset=offset)
        clauses: list[str] = []
        params: list[Any] = []
        idx = 1

        if organization_id is not None:
            clauses.append(f"organization_id = ${idx}")
            params.append(organization_id)
            idx += 1
        if status is not None:
            status_val = status.value if hasattr(status, "value") else status
            clauses.append(f"status = ${idx}")
            params.append(status_val)
            idx += 1
        if metadata_filter:
            clauses.append(f"metadata @> ${idx}::jsonb")
            # Pass the dict directly — the registered jsonb codec encodes it.
            # json.dumps() here would double-encode and break containment.
            params.append(metadata_filter)
            idx += 1

        where = "WHERE " + " AND ".join(clauses) if clauses else ""
        query = (
            f"SELECT * FROM rooms {where}"  # nosec B608
            f' ORDER BY created_at, id COLLATE "C" LIMIT ${idx} OFFSET ${idx + 1}'
        )
        params.extend([limit, offset])
        with (
            self._query_span("find_rooms", "rooms"),
            self._values_withheld("a room"),
        ):
            async with self._acquire() as conn:
                rows = await conn.fetch(query, *params)
        return [_row_to_room(r) for r in rows]

    async def find_latest_room(
        self,
        participant_id: str,
        channel_type: str | None = None,
        status: str | None = None,
    ) -> Room | None:
        with self._values_withheld("a room"):
            params: list[Any] = [participant_id]
            idx = 2

            base = (
                "SELECT r.* FROM rooms r WHERE ("
                "  EXISTS (SELECT 1 FROM participants p WHERE p.room_id = r.id AND p.id = $1)"
                "  OR EXISTS ("
                "    SELECT 1 FROM bindings b WHERE b.room_id = r.id AND b.participant_id = $1"
            )
            if channel_type is not None:
                ct_val = channel_type.value if hasattr(channel_type, "value") else channel_type
                base += f" AND b.channel_type = ${idx}"
                params.append(ct_val)
                idx += 1
            base += "  ))"

            if status is not None:
                status_val = status.value if hasattr(status, "value") else status
                base += f" AND r.status = ${idx}"
                params.append(status_val)
                idx += 1

            base += ' ORDER BY r.created_at DESC, r.id COLLATE "C" DESC LIMIT 1'

            async with self._acquire() as conn:
                row = await conn.fetchrow(base, *params)
            if row is None:
                return None
            return _row_to_room(row)

    async def find_room_id_by_channel(
        self,
        channel_id: str,
        status: str | None = None,
    ) -> str | None:
        statuses = None if status is None else [RoomStatus(status)]
        matches = await self.find_room_ids_by_channel(channel_id, RoomFilter(statuses=statuses), 1)
        return matches[0] if matches else None

    async def find_room_id_by_binding(
        self,
        channel_id: str,
        participant_id: str,
        identity_id: str | None = None,
        room_filter: RoomFilter | None = None,
        *,
        recipient_key: str | None = None,
    ) -> str | None:
        with self._values_withheld("a room"):
            # Newest room first, id as tie-breaker, like the other stores. A
            # binding naming no correspondent, not a group, names its recipient
            # (RFC §5.7): its value under the key, a string that is not blank or
            # an integer, a number whose text has digits only (a float keeps its
            # fraction, 4242.0). Two branches, each read through
            # idx_bindings_channel_participant: the bindings naming one of the
            # names, and the channel's bindings naming no one, which the kit
            # leaves only where no recipient was given or a binding was written
            # to the store directly; an OR of both would read every binding of
            # the channel.
            names = sorted(sender_names(participant_id, identity_id))
            params: list[Any] = [channel_id, names]
            branches = [
                "SELECT b.room_id, r.created_at FROM bindings b JOIN rooms r ON r.id = b.room_id"  # nosec B608  # fragments are internal, values parameterised
                " WHERE b.channel_id = $1 AND b.participant_id = ANY($2::text[])"
                + _room_filter(params, room_filter)
            ]
            # The value is compared to the address: a blank address finds none.
            if recipient_key is not None and participant_id.strip():
                params += [recipient_key, participant_id]
                key, address = len(params) - 1, len(params)
                branches.append(
                    # The fragments are internal, the values parameterised.
                    "SELECT b.room_id, r.created_at"  # nosec B608
                    " FROM bindings b JOIN rooms r ON r.id = b.room_id"
                    " WHERE b.channel_id = $1 AND b.participant_id IS NULL AND NOT b.is_group"
                    f" AND CASE jsonb_typeof(b.metadata -> ${key}) WHEN 'string' THEN true"
                    f" WHEN 'number' THEN b.metadata ->> ${key} ~ '^-?[0-9]+$' ELSE false END"
                    f" AND b.metadata ->> ${key} = ${address}" + _room_filter(params, room_filter)
                )
            query = (
                f"SELECT room_id FROM ({' UNION ALL '.join(branches)}) found"  # nosec B608  # fragments are internal, values parameterised
                ' ORDER BY created_at DESC, room_id COLLATE "C" DESC LIMIT 1'
            )
            async with self._acquire() as conn:
                row = await conn.fetchrow(query, *params)
            return row["room_id"] if row is not None else None

    async def find_room_id_by_participant(
        self,
        channel_id: str,
        participant_id: str,
        identity_id: str | None = None,
        room_filter: RoomFilter | None = None,
    ) -> str | None:
        with self._values_withheld("a room"):
            # Newest room first, id as tie-breaker, like the other stores. The
            # participant is reached through the channel whatever its status
            # (RFC §5.5), and named by its id, its identity or the sender's own
            # record (RFC §11.2).
            names = sorted(participant_names(channel_id, participant_id, identity_id))
            query = (
                "SELECT p.room_id FROM participants p JOIN rooms r ON r.id = p.room_id"
                " WHERE (p.id = ANY($1::text[]) OR p.identity_id = ANY($1::text[]))"
                " AND $2 = ANY(p.connected_via)"
            )
            params: list[Any] = [names, channel_id]
            query += _room_filter(params, room_filter)
            query += ' ORDER BY r.created_at DESC, p.room_id COLLATE "C" DESC LIMIT 1'
            async with self._acquire() as conn:
                row = await conn.fetchrow(query, *params)
            return row["room_id"] if row is not None else None

    async def find_room_ids_by_channel(
        self,
        channel_id: str,
        room_filter: RoomFilter | None = None,
        limit: int = 2,
        *,
        group: bool | None = None,
    ) -> list[str]:
        refuse_negative(limit=limit)
        with self._values_withheld("a room"):
            # ORDER BY is not decoration here: without it the planner picks the row
            # and the same stored state can route two different ways, in the same
            # deployment (RFC §10.4). Ordered like the in-memory store — oldest
            # room first, id as tie-breaker — so the two agree.
            params: list[Any] = [channel_id]
            query = (
                "SELECT b.room_id FROM bindings b JOIN rooms r ON r.id = b.room_id"
                " WHERE b.channel_id = $1"
            )
            query += _room_filter(params, room_filter)
            if group is not None:
                params.append(group)
                query += f" AND b.is_group = ${len(params)}"
            params.append(limit)
            query += f' ORDER BY r.created_at, b.room_id COLLATE "C" LIMIT ${len(params)}'
            async with self._acquire() as conn:
                rows = await conn.fetch(query, *params)
            return [row["room_id"] for row in rows]

        # ── Event operations ─────────────────────────────────────────

    async def add_event(self, event: RoomEvent) -> RoomEvent:
        refuse_unwritable(event)
        event = json_formed(event)
        with (
            self._query_span("add_event", "events"),
            self._values_withheld("an event"),
            self._room_reference(event.room_id),
        ):
            async with (
                self._a_held_id_as_such(event.id),
                self._acquire() as conn,
                conn.transaction(),
            ):
                # The room first, then the key, read under its hold (RFC
                # §14.3), before the index: the other stores refuse an event
                # at an index and a key both held for its key (RFC §13.4).
                await _observe_event_index(conn, event.room_id, event.index)
                await _refuse_a_held_key(
                    conn,
                    event,
                    self._asyncpg.DataError,
                    room_id=event.room_id,
                    read=_HELD_KEY_OF_AN_ADD,
                )
                await _insert_event(conn, event, self._asyncpg.DataError)
        return event

    async def get_event(self, event_id: str) -> RoomEvent | None:
        with (
            self._query_span("get_event", "events"),
            self._values_withheld("an event"),
        ):
            async with self._acquire() as conn:
                row = await conn.fetchrow("SELECT * FROM events WHERE id = $1", event_id)
        if row is None:
            return None
        return _row_to_event(row)

    async def update_event(self, event: RoomEvent) -> RoomEvent:
        refuse_unwritable(event)
        event = json_formed(event)
        # In one transaction, the event's room held first, then its row and
        # the room's sequence: the order of a commit and a deletion.
        with (
            self._query_span("update_event", "events"),
            self._values_withheld("an event"),
        ):
            async with self._acquire() as conn, conn.transaction():
                held = await _hold_room_first(conn, event.room_id)
                if not held or not await _update_event_row(
                    conn, event, self._asyncpg.DataError, room_id=event.room_id
                ):
                    raise target_gone(event)
        return event

    async def write_change_target(self, room_id: str, target: RoomEvent) -> None:
        # The target's row, and its edits' marks when it is now deleted, in
        # one transaction; no row of the change (RFC §10.3).
        refuse_unwritable(target)
        target = json_formed(target)
        with (
            self._query_span("write_change_target", "events"),
            self._values_withheld("an event"),
        ):
            async with self._acquire() as conn, conn.transaction():
                if not await _hold_room_first(conn, room_id):
                    raise target_gone(target)
                if not await _update_event_row(
                    conn, target, self._asyncpg.DataError, room_id=room_id
                ):
                    raise target_gone(target)
                if is_marked_deleted(target):
                    await _mark_edits_deleted(conn, room_id, target.id)

    async def record_delivery_results(
        self, room_id: str, event_id: str, results: dict[str, Any]
    ) -> None:
        # The column alone: the rest of the row, a change committed since
        # included, stays as stored.
        results = json_formed_results(results)
        with self._query_span("record_delivery_results", "events"):
            async with self._acquire() as conn:
                with values_withheld("an event", self._asyncpg.DataError, _RECORD_COLUMNS):
                    await conn.execute(
                        "UPDATE events SET delivery_results = $3 WHERE id = $1 AND room_id = $2",
                        event_id,
                        room_id,
                        results,
                    )

    async def delete_event(
        self, room_id: str, event_id: str, *, cascade_replies: bool = True
    ) -> list[RoomEvent]:
        with (
            self._query_span("delete_event", "events"),
            self._values_withheld("an event"),
        ):
            async with self._acquire() as conn, conn.transaction():
                if not await _hold_room_first(conn, room_id):
                    return []
                root = await conn.fetchval(
                    "SELECT 1 FROM events WHERE room_id = $1 AND id = $2", room_id, event_id
                )
                if root is None:
                    return []
                rows = await conn.fetch(
                    "DELETE FROM events WHERE room_id = $1"
                    " AND (id = $2 OR ($3 AND parent_event_id = $2)) RETURNING *",
                    room_id,
                    event_id,
                    cascade_replies,
                )
                # The edits and deletes of every event removed (RFC §10.3).
                changes = await conn.fetch(
                    "DELETE FROM events WHERE room_id = $1"
                    " AND content->>'type' IN ('edit', 'delete')"
                    " AND content->>'target_event_id' = ANY($2::text[]) RETURNING *",
                    room_id,
                    [row["id"] for row in rows],
                )
        # The root, its replies, then the changes, each in index order:
        # RETURNING order is not guaranteed.
        thread = sorted(rows, key=lambda row: (row["id"] != event_id, row["index"]))
        ordered = [*thread, *sorted(changes, key=lambda row: row["index"])]
        return [_row_to_event(row) for row in ordered]

    async def list_events(
        self,
        room_id: str,
        offset: int = 0,
        limit: int = 50,
        visibility_filter: str | None = None,
        *,
        after_index: int | None = None,
        before_index: int | None = None,
        event_filter: EventFilter | None = None,
        newest_first: bool = False,
    ) -> list[RoomEvent]:
        if after_index is not None and before_index is not None:
            raise ValueError("after_index and before_index are mutually exclusive")
        refuse_negative(limit=limit, offset=offset)

        use_cursor = after_index is not None or before_index is not None

        conditions = ["room_id = $1"]
        params: list[object] = [room_id]
        idx = 2

        if after_index is not None:
            conditions.append(f"index > ${idx}")
            params.append(after_index)
            idx += 1
        elif before_index is not None:
            conditions.append(f"index < ${idx}")
            params.append(before_index)
            idx += 1

        # Visibility: event_filter.visibility takes precedence.
        effective_visibility = (
            event_filter.visibility
            if event_filter is not None and event_filter.visibility is not None
            else visibility_filter
        )
        idx = self._apply_event_filter_sql(
            event_filter, conditions, params, idx, visibility=effective_visibility
        )

        where = " AND ".join(conditions)

        # The page is rendered by ``index`` whatever the window (RFC §14.1):
        # ``created_at`` is stamped when the event is built and the index
        # reserved at commit, so the two disagree under concurrent commits and
        # backfills. ``created_at, id`` only break ties between events stored
        # without an index (``add_event`` leaves the model default 0).
        descending = before_index is not None or (newest_first and not use_cursor)
        order_col = (
            "index DESC, created_at DESC, id DESC" if descending else "index, created_at, id"
        )

        query = f"SELECT * FROM events WHERE {where} ORDER BY {order_col}"  # nosec B608

        query += f" LIMIT ${idx}"
        params.append(limit)
        idx += 1

        if not use_cursor:
            query += f" OFFSET ${idx}"
            params.append(offset)

        with (
            self._query_span("list_events", "events"),
            self._values_withheld("an event"),
        ):
            async with self._acquire() as conn:
                rows = await conn.fetch(query, *params)

        events = [_row_to_event(r) for r in rows]
        if descending:
            events.reverse()
        return events

    @staticmethod
    def _apply_event_filter_sql(
        ef: EventFilter | None,
        conditions: list[str],
        params: list[object],
        idx: int,
        *,
        visibility: str | None = None,
    ) -> int:
        """Append the row conditions of a page, or of the count that stands for
        it, under ``ef``. Returns the next parameter index.

        The one constructor behind :meth:`list_events` and
        :meth:`get_event_count`, so the two never diverge on a criterion: the
        visibility the caller resolved, then the filter's own fields, then the
        received-rows default (RFC §14.1) unless ``include_blocked`` lifts it.
        In SQL, so a page is cut after the refused rows are gone, not before.
        """
        if visibility is not None:
            conditions.append(f"visibility = ${idx}")
            params.append(visibility)
            idx += 1
        if ef is None:
            conditions.append(f"status != ${idx}")
            params.append(EventStatus.BLOCKED.value)
            return idx + 1
        if ef.event_types is not None:
            conditions.append(f"type = ANY(${idx})")
            params.append([t.value for t in ef.event_types])
            idx += 1
        if ef.exclude_types is not None:
            conditions.append(f"type != ALL(${idx})")
            params.append([t.value for t in ef.exclude_types])
            idx += 1
        if ef.source_channel_id is not None:
            conditions.append(f"source_channel_id = ${idx}")
            params.append(ef.source_channel_id)
            idx += 1
        if ef.source_channel_type is not None:
            conditions.append(f"source_channel_type = ${idx}")
            params.append(ef.source_channel_type.value)
            idx += 1
        if ef.correlation_id is not None:
            conditions.append(f"correlation_id = ${idx}")
            params.append(ef.correlation_id)
            idx += 1
        if ef.responds_to is not None:
            conditions.append(f"responds_to = ${idx}")
            params.append(ef.responds_to)
            idx += 1
        if ef.participant_id is not None:
            conditions.append(f"source_participant_id = ${idx}")
            params.append(ef.participant_id)
            idx += 1
        if ef.parent_event_id is not None:
            conditions.append(f"parent_event_id = ${idx}")
            params.append(ef.parent_event_id)
            idx += 1
        if ef.top_level_only:
            conditions.append("parent_event_id IS NULL")
        if ef.after_time is not None:
            conditions.append(f"created_at > ${idx}")
            params.append(in_utc(ef.after_time))
            idx += 1
        if ef.before_time is not None:
            conditions.append(f"created_at < ${idx}")
            params.append(in_utc(ef.before_time))
            idx += 1
        if not includes_blocked(ef):
            conditions.append(f"status != ${idx}")
            params.append(EventStatus.BLOCKED.value)
            idx += 1
        return idx

    async def get_thread_summaries(
        self, room_id: str, root_event_ids: list[str]
    ) -> dict[str, ThreadSummary]:
        if not root_event_ids:
            return {}
        query = (
            "SELECT parent_event_id, count(*) AS reply_count, "
            "max(created_at) AS last_reply_at "
            "FROM events "
            "WHERE room_id = $1 AND parent_event_id = ANY($2) AND status != $3 "
            "GROUP BY parent_event_id"
        )
        with (
            self._query_span("get_thread_summaries", "events"),
            self._values_withheld("an event"),
        ):
            async with self._acquire() as conn:
                rows = await conn.fetch(query, room_id, root_event_ids, EventStatus.BLOCKED.value)
        return {
            row["parent_event_id"]: ThreadSummary(
                root_event_id=row["parent_event_id"],
                reply_count=row["reply_count"],
                last_reply_at=row["last_reply_at"],
            )
            for row in rows
        }

    async def check_idempotency(self, room_id: str, key: str, *, channel_id: str | None) -> bool:
        with self._values_withheld("an event"):
            # No channel: any channel of the room, a proactive key's scope (RFC
            # §22.1), read through idx_events_room_idempotency.
            if channel_id is None:
                query = "SELECT 1 FROM events WHERE room_id = $1 AND idempotency_key = $2 LIMIT 1"
                params: tuple[str, ...] = (room_id, key)
            else:
                query = (
                    "SELECT 1 FROM events WHERE room_id = $1 AND source_channel_id = $2"
                    " AND idempotency_key = $3"
                )
                params = (room_id, channel_id, key)
            async with self._acquire() as conn:
                row = await conn.fetchrow(query, *params)
            return row is not None

    async def get_event_by_idempotency_key(
        self, room_id: str, key: str, *, channel_id: str | None
    ) -> RoomEvent | None:
        with (
            self._query_span("get_event_by_idempotency_key", "events"),
            self._values_withheld("an event"),
        ):
            async with self._acquire() as conn:
                if channel_id is None:
                    row = await conn.fetchrow(
                        "SELECT * FROM events WHERE room_id = $1 AND idempotency_key = $2"
                        ' ORDER BY "index" LIMIT 1',
                        room_id,
                        key,
                    )
                else:
                    row = await conn.fetchrow(
                        "SELECT * FROM events WHERE room_id = $1 AND source_channel_id = $2"
                        " AND idempotency_key = $3",
                        room_id,
                        channel_id,
                        key,
                    )
        return _row_to_event(row) if row is not None else None

    async def get_event_count(self, room_id: str, event_filter: EventFilter | None = None) -> int:
        conditions = ["room_id = $1"]
        params: list[object] = [room_id]
        if event_filter is not None:
            # The conditions of a ``list_events`` page under this filter, and
            # no page (RFC §14.1).
            self._apply_event_filter_sql(
                event_filter, conditions, params, 2, visibility=event_filter.visibility
            )
        query = f"SELECT count(*) AS cnt FROM events WHERE {' AND '.join(conditions)}"  # nosec B608
        with (
            self._query_span("get_event_count", "events"),
            self._values_withheld("an event"),
        ):
            async with self._acquire() as conn:
                row = await conn.fetchrow(query, *params)
        return row["cnt"] if row else 0

    async def add_event_auto_index(self, room_id: str, event: RoomEvent) -> RoomEvent:
        """Atomically assign the next index and store the event in one transaction.

        A per-room high-water mark serialises concurrent assignments and is
        never decremented when events are deleted.
        """
        refuse_unwritable(event)
        event = json_formed(event)
        with (
            self._query_span("add_event_auto_index", "events"),
            self._values_withheld("an event"),
            self._room_reference(room_id),
        ):
            async with (
                self._a_held_id_as_such(event.id),
                self._acquire() as conn,
                conn.transaction(),
            ):
                next_idx = await _reserve_event_index(conn, room_id)
                indexed = event.model_copy(update={"index": next_idx})
                await _insert_event(conn, indexed, self._asyncpg.DataError)
        return indexed

    async def commit_event(
        self,
        room_id: str,
        event: RoomEvent,
        *,
        target: RoomEvent | None = None,
        activity: bool = True,
    ) -> RoomEvent:
        """Atomic commit (RFC §10.1 step 12 / §8.1 / §14.3) in ONE transaction.

        ``SELECT ... FOR UPDATE`` on the room row serializes counter updates
        for the same room across connections (i.e. across processes); a
        per-room high-water mark reserves the index, then the event and counters
        (``event_count`` / ``latest_index`` / ``timers.last_activity_at``)
        updated together, so the timeline and the counters can never diverge —
        even under a crash or without a cross-process room lock. A change's
        *target* is written in the same transaction, which rolls back whole
        when the room no longer holds it. Only an *activity* commit moves
        ``last_activity_at`` and resumes a PAUSED room (RFC §5.1).
        """
        refuse_unwritable(event, target)
        event = json_formed(event)
        target = json_formed(target)
        with (
            self._query_span("commit_event", "events"),
            self._values_withheld("an event"),
        ):
            async with (
                self._a_held_id_as_such(event.id),
                self._acquire() as conn,
                conn.transaction(),
            ):
                room_row = await conn.fetchrow(
                    "SELECT * FROM rooms WHERE id = $1 FOR UPDATE",
                    room_id,
                )
                if room_row is None:
                    raise RoomNotFoundError(room_id)
                if target is not None and not await _update_event_row(
                    conn, target, self._asyncpg.DataError, room_id=room_id
                ):
                    raise target_gone(target)
                if target is not None and deletes_edits(event, target):
                    await _mark_edits_deleted(conn, room_id, target.id)
                next_idx = await _reserve_event_index(conn, room_id)
                indexed = event.model_copy(update={"index": next_idx})
                await _insert_event(conn, indexed, self._asyncpg.DataError)
                room = _row_to_room(room_row)
                room = room.model_copy(update=committed_state(room, activity))
                await conn.execute(
                    "UPDATE rooms SET event_count = $2, latest_index = $3, timers = $4,"
                    " status = $5, paused_at = $6, updated_at = $7"
                    " WHERE id = $1",
                    room_id,
                    # RFC §10.1 step 12 spells this "event_count += 1", and
                    # that is what it is: the room row is already held FOR
                    # UPDATE above, so the increment is free. Recomputing it
                    # with COUNT(*) instead scanned the room's entire
                    # timeline on every single inbound — a per-message cost
                    # that grew with the room's history. The counter is a
                    # best-effort tally (see the ABC); get_event_count() is
                    # the exact count, on demand, for callers who need one.
                    room.event_count + 1,
                    next_idx,
                    # Pass the dict directly — the registered jsonb codec
                    # encodes it; json.dumps() here would double-encode.
                    room.timers.model_dump(mode="json"),
                    room.status.value,
                    room.paused_at,
                    room.updated_at,
                )
        return indexed

    # ── Binding operations ───────────────────────────────────────

    async def add_binding(self, binding: ChannelBinding) -> ChannelBinding:
        binding = json_formed_record(binding)
        with (
            self._query_span("add_binding", "bindings"),
            self._values_withheld("a binding", "add_binding"),
            self._room_reference(binding.room_id),
        ):
            async with self._acquire() as conn:
                await conn.execute(
                    "INSERT INTO bindings"
                    " (channel_id, room_id, channel_type, category, direction,"
                    "  access, muted, output_muted, visibility, participant_id,"
                    "  last_read_index, attached_at, capabilities, metadata,"
                    "  rate_limit, retry_policy, is_group)"
                    " VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17)"
                    " ON CONFLICT (room_id, channel_id) DO UPDATE SET"
                    "  channel_type=$3, category=$4, direction=$5, access=$6,"
                    "  muted=$7, output_muted=$8, visibility=$9, participant_id=$10,"
                    "  last_read_index=$11, capabilities=$13, metadata=$14,"
                    "  rate_limit=$15, retry_policy=$16, is_group=$17",
                    binding.channel_id,
                    binding.room_id,
                    binding.channel_type.value,
                    binding.category.value,
                    binding.direction.value,
                    binding.access.value,
                    binding.muted,
                    binding.output_muted,
                    binding.visibility,
                    binding.participant_id,
                    binding.last_read_index,
                    binding.attached_at,
                    binding.capabilities.model_dump(mode="json"),
                    binding.metadata,
                    binding.rate_limit.model_dump(mode="json") if binding.rate_limit else None,
                    binding.retry_policy.model_dump(mode="json") if binding.retry_policy else None,
                    binding.group,
                )
        return binding

    async def get_binding(self, room_id: str, channel_id: str) -> ChannelBinding | None:
        with (
            self._query_span("get_binding", "bindings"),
            self._values_withheld("a binding"),
        ):
            async with self._acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT * FROM bindings WHERE room_id = $1 AND channel_id = $2",
                    room_id,
                    channel_id,
                )
        if row is None:
            return None
        return _row_to_binding(row)

    async def update_binding(self, binding: ChannelBinding) -> ChannelBinding:
        binding = json_formed_record(binding)
        with (
            self._query_span("update_binding", "bindings"),
            self._values_withheld("a binding", "update_binding"),
        ):
            async with self._acquire() as conn:
                tag = await conn.execute(
                    "UPDATE bindings SET channel_type=$3, category=$4, direction=$5,"
                    " access=$6, muted=$7, output_muted=$8, visibility=$9,"
                    " participant_id=$10, last_read_index=$11, capabilities=$12, metadata=$13,"
                    " rate_limit=$14, retry_policy=$15, is_group=$16"
                    " WHERE room_id=$1 AND channel_id=$2",
                    binding.room_id,
                    binding.channel_id,
                    binding.channel_type.value,
                    binding.category.value,
                    binding.direction.value,
                    binding.access.value,
                    binding.muted,
                    binding.output_muted,
                    binding.visibility,
                    binding.participant_id,
                    binding.last_read_index,
                    binding.capabilities.model_dump(mode="json"),
                    binding.metadata,
                    binding.rate_limit.model_dump(mode="json") if binding.rate_limit else None,
                    binding.retry_policy.model_dump(mode="json") if binding.retry_policy else None,
                    binding.group,
                )
                if tag == "UPDATE 0" and not await conn.fetchval(
                    "SELECT 1 FROM rooms WHERE id = $1", binding.room_id
                ):
                    raise RoomNotFoundError(binding.room_id)
        return binding

    async def remove_binding(self, room_id: str, channel_id: str) -> bool:
        with (
            self._query_span("remove_binding", "bindings"),
            self._values_withheld("a binding", "remove_binding"),
        ):
            async with self._acquire() as conn:
                tag = await conn.execute(
                    "DELETE FROM bindings WHERE room_id = $1 AND channel_id = $2",
                    room_id,
                    channel_id,
                )
        return bool(tag == "DELETE 1")

    async def list_bindings(self, room_id: str) -> list[ChannelBinding]:
        with (
            self._query_span("list_bindings", "bindings"),
            self._values_withheld("a binding"),
        ):
            async with self._acquire() as conn:
                rows = await conn.fetch(
                    "SELECT * FROM bindings WHERE room_id = $1 ORDER BY attachment_order",
                    room_id,
                )
        return [_row_to_binding(r) for r in rows]

    # ── Participant operations ───────────────────────────────────

    async def add_participant(self, participant: Participant) -> Participant:
        participant = json_formed_record(participant)
        with (
            self._query_span("add_participant", "participants"),
            self._values_withheld("a participant", "add_participant"),
        ):
            async with self._acquire() as conn:
                try:
                    await _insert_participant(conn, participant)
                except self._asyncpg.ForeignKeyViolationError as exc:
                    # The table's one foreign key is its room's (RFC §14.3).
                    raise RoomNotFoundError(participant.room_id) from exc
        return participant

    async def get_participant(self, room_id: str, participant_id: str) -> Participant | None:
        with (
            self._query_span("get_participant", "participants"),
            self._values_withheld("a participant"),
        ):
            async with self._acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT * FROM participants WHERE room_id = $1 AND id = $2",
                    room_id,
                    participant_id,
                )
        if row is None:
            return None
        return _row_to_participant(row)

    async def update_participant(self, participant: Participant) -> Participant:
        participant = json_formed_record(participant)
        with (
            self._query_span("update_participant", "participants"),
            self._values_withheld("a participant", "update_participant"),
        ):
            async with self._acquire() as conn:
                status = await conn.execute(
                    "UPDATE participants SET channel_id=$3, display_name=$4, role=$5,"
                    " status=$6, identification=$7, identity_id=$8, external_id=$9,"
                    " resolved_at=$10, resolved_by=$11, metadata=$12, connected_via=$13,"
                    " candidates=$14"
                    " WHERE room_id=$1 AND id=$2",
                    participant.room_id,
                    participant.id,
                    participant.channel_id,
                    participant.display_name,
                    participant.role.value,
                    participant.status.value,
                    participant.identification.value,
                    participant.identity_id,
                    participant.external_id,
                    participant.resolved_at,
                    participant.resolved_by,
                    participant.metadata,
                    participant.connected_via,
                    participant.candidates,
                )
        if status == "UPDATE 0":
            raise participant_missing(participant)
        return participant

    async def delete_participant(self, room_id: str, participant_id: str) -> None:
        with (
            self._query_span("delete_participant", "participants"),
            self._values_withheld("a participant", "delete_participant"),
        ):
            async with self._acquire() as conn:
                await conn.execute(
                    "DELETE FROM participants WHERE room_id = $1 AND id = $2",
                    room_id,
                    participant_id,
                )

    async def list_participants(self, room_id: str) -> list[Participant]:
        with (
            self._query_span("list_participants", "participants"),
            self._values_withheld("a participant"),
        ):
            async with self._acquire() as conn:
                rows = await conn.fetch(
                    "SELECT * FROM participants WHERE room_id = $1",
                    room_id,
                )
        return [_row_to_participant(r) for r in rows]

    async def load_room_context(
        self, room_id: str
    ) -> tuple[Room | None, list[ChannelBinding], list[Participant]]:
        """The three room-scoped reads over ONE pooled connection.

        Same queries as the default implementation, one checkout instead of
        three. asyncpg resets a connection on release
        (``pg_advisory_unlock_all(); CLOSE ALL; UNLISTEN *; RESET ALL;``), so
        each checkout costs a full extra round trip — on the inbound path that
        overhead is the same order as the reads it wraps.
        """
        with (
            self._query_span("load_room_context", "rooms"),
            self._values_withheld("a room"),
        ):
            async with self._acquire() as conn:
                room_row = await conn.fetchrow("SELECT * FROM rooms WHERE id = $1", room_id)
                if room_row is None:
                    return None, [], []
                binding_rows = await conn.fetch(
                    "SELECT * FROM bindings WHERE room_id = $1 ORDER BY attachment_order", room_id
                )
                participant_rows = await conn.fetch(
                    "SELECT * FROM participants WHERE room_id = $1", room_id
                )
        return (
            _row_to_room(room_row),
            [_row_to_binding(r) for r in binding_rows],
            [_row_to_participant(r) for r in participant_rows],
        )

    # ── Read tracking ────────────────────────────────────────────

    async def mark_read(self, room_id: str, channel_id: str, event_id: str) -> None:
        refuse_unkept("a read marker", room_id=room_id, channel_id=channel_id, event_id=event_id)
        # An event of another room, or none, marks nothing; a marker is a
        # high-water mark, it never moves back.
        with self._values_withheld("a read marker", "mark_read"):
            async with self._acquire() as conn:
                await conn.execute(
                    "INSERT INTO read_markers (room_id, channel_id, event_index)"
                    " SELECT $1, $2, index FROM events WHERE id = $3 AND room_id = $1"
                    " ON CONFLICT (room_id, channel_id) DO UPDATE"
                    " SET event_index = GREATEST(read_markers.event_index, EXCLUDED.event_index)",
                    room_id,
                    channel_id,
                    event_id,
                )

    async def mark_all_read(self, room_id: str, channel_id: str) -> None:
        refuse_unkept("a read marker", room_id=room_id, channel_id=channel_id)
        # An empty room gets no marker: a marker at 0 would read its first
        # event, index 0, before it arrives.
        with self._values_withheld("a read marker", "mark_all_read"):
            async with self._acquire() as conn:
                await conn.execute(
                    "INSERT INTO read_markers (room_id, channel_id, event_index)"
                    " SELECT $1, $2, MAX(index) FROM events WHERE room_id = $1"
                    " HAVING MAX(index) IS NOT NULL"
                    " ON CONFLICT (room_id, channel_id) DO UPDATE"
                    " SET event_index = GREATEST(read_markers.event_index, EXCLUDED.event_index)",
                    room_id,
                    channel_id,
                )

    async def get_unread_count(self, room_id: str, channel_id: str) -> int:
        with self._values_withheld("a read marker"):
            async with self._acquire() as conn:
                marker = await conn.fetchrow(
                    "SELECT event_index FROM read_markers WHERE room_id = $1 AND channel_id = $2",
                    room_id,
                    channel_id,
                )
                if marker is None:
                    row = await conn.fetchrow(
                        "SELECT count(*) AS cnt FROM events WHERE room_id = $1",
                        room_id,
                    )
                    return row["cnt"] if row else 0

                row = await conn.fetchrow(
                    "SELECT count(*) AS cnt FROM events WHERE room_id = $1 AND index > $2",
                    room_id,
                    marker["event_index"],
                )
                return row["cnt"] if row else 0

    async def list_read_markers(self, room_id: str) -> dict[str, int]:
        with self._values_withheld("a read marker"):
            async with self._acquire() as conn:
                rows = await conn.fetch(
                    "SELECT channel_id, event_index FROM read_markers WHERE room_id = $1",
                    room_id,
                )
            return {r["channel_id"]: r["event_index"] for r in rows}

        # ── Identity operations ──────────────────────────────────────

    async def create_identity(self, identity: Identity) -> Identity:
        identity = json_formed_record(identity)
        with self._values_withheld("an identity"):
            async with self._acquire() as conn, conn.transaction():
                # Under an id the store holds it replaces the stored identity, within
                # its organization only: an identity of another is never overwritten
                # (RFC §5.6, §17.2). The refusal is the write's own, so that a
                # creation racing another's reads it once that commits.
                with self._values_withheld("an identity", "create_identity"):
                    status = await conn.execute(
                        "INSERT INTO identities"
                        " (id, organization_id, display_name, email, phone, channel_addresses,"
                        "  external_id, external_ids, metadata)"
                        " VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)"
                        " ON CONFLICT (id) DO UPDATE SET"
                        "  organization_id=$2, display_name=$3, email=$4, phone=$5,"
                        "  channel_addresses=$6, external_id=$7, external_ids=$8, metadata=$9"
                        " WHERE COALESCE(identities.organization_id, '') = COALESCE($2, '')",
                        identity.id,
                        identity.organization_id,
                        identity.display_name,
                        identity.email,
                        identity.phone,
                        identity.channel_addresses,
                        identity.external_id,
                        identity.external_ids,
                        identity.metadata,
                    )
                if status == "INSERT 0 0":
                    raise IdentityNotFoundError(f"Identity {identity.id} not found")
                # In one order whoever files them, so that two replacements taking
                # each other's addresses never wait on each other's rows. A row no read
                # serves is the exception: taken over, it stays locked while the removal
                # below waits, and two writers on such rows can still deadlock (RMK-1394).
                declared = sorted(
                    (ch_type, addr)
                    for ch_type, addresses in identity.channel_addresses.items()
                    for addr in addresses
                )
                for ch_type, addr in declared:
                    # The identity's own organization: an address declared on
                    # the identity belongs to the tenant that owns it.
                    await _file_address(
                        conn, ch_type, addr, identity.id, identity.organization_id or ""
                    )
                # What it no longer holds stops resolving to it, a row of another
                # scope for an address it keeps among them (RFC §17.2). After the filing,
                # so that a replacement refused for an address it takes from another
                # has locked nothing that other is removing.
                await conn.execute(
                    "DELETE FROM identity_addresses WHERE identity_id = $1"
                    " AND (organization_id <> $4 OR NOT EXISTS ("
                    " SELECT 1 FROM unnest($2::text[], $3::text[]) AS kept(channel_type, address)"
                    " WHERE kept.channel_type = identity_addresses.channel_type"
                    " AND kept.address = identity_addresses.address))",
                    identity.id,
                    [ch_type for ch_type, _ in declared],
                    [addr for _, addr in declared],
                    identity.organization_id or "",
                )
        return identity

    async def get_identity(self, identity_id: str) -> Identity | None:
        with self._values_withheld("an identity"):
            async with self._acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT * FROM identities WHERE id = $1",
                    identity_id,
                )
            return _row_to_identity(row) if row is not None else None

    async def resolve_identity(
        self, channel_type: str, address: str, organization_id: str | None = None
    ) -> Identity | None:
        with self._values_withheld("an identity", "resolve_identity"):
            async with self._acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT i.* FROM identity_addresses ia"
                    " JOIN identities i ON i.id = ia.identity_id"
                    " WHERE ia.channel_type = $1 AND ia.address = $2"
                    " AND ia.organization_id = $3"
                    # An identity is read in its own organization only (RFC §17.2),
                    # whatever a row left by an upgrade or written directly says.
                    " AND COALESCE(i.organization_id, '') = ia.organization_id",
                    channel_type,
                    address,
                    organization_id or "",
                )
        if row is None:
            return None
        try:
            return _row_to_identity(row)
        except ValueError:
            # It serves no read, and the row is quoted nowhere: it may be another
            # organization's (HITL 4ee4d298, 70fef50d).
            logger.warning("Identity %s has a record the model cannot read", row["id"])
            return None

    async def link_address(
        self,
        identity_id: str,
        channel_type: str,
        address: str,
        organization_id: str | None = None,
    ) -> None:
        refuse_unkept(
            "an identity",
            identity_id=identity_id,
            channel_type=channel_type,
            address=address,
            organization_id=organization_id,
        )
        with self._values_withheld("an identity"):
            async with self._acquire() as conn, conn.transaction():
                ch_addr = await _locked_addresses(conn, identity_id, organization_id)
                await _file_address(
                    conn, channel_type, address, identity_id, organization_id or ""
                )
                current = ch_addr.get(channel_type, [])
                if address not in current:
                    ch_addr = {**ch_addr, channel_type: [*current, address]}
                    await conn.execute(
                        "UPDATE identities SET channel_addresses = $2 WHERE id = $1",
                        identity_id,
                        ch_addr,
                    )

    async def unlink_address(
        self,
        identity_id: str,
        channel_type: str,
        address: str,
        organization_id: str | None = None,
    ) -> None:
        with self._values_withheld("an identity"):
            async with self._acquire() as conn, conn.transaction():
                ch_addr = await _locked_addresses(conn, identity_id, organization_id)
                # Its own rows only, in every scope: an address another identity holds
                # stays theirs, and a row an upgrade left elsewhere goes with the link.
                await conn.execute(
                    "DELETE FROM identity_addresses WHERE channel_type = $1 AND address = $2"
                    " AND identity_id = $3",
                    channel_type,
                    address,
                    identity_id,
                )
                remaining = without_address(ch_addr, channel_type, address)
                if remaining != ch_addr:
                    await conn.execute(
                        "UPDATE identities SET channel_addresses = $2 WHERE id = $1",
                        identity_id,
                        remaining,
                    )

    # ── Verification operations (RFC §11.7) ──────────────────────

    async def get_verification(
        self, identity_id: str, organization_id: str | None = None
    ) -> Verification | None:
        with self._values_withheld("a verification"):
            async with self._acquire() as conn:
                data = await conn.fetchval(
                    "SELECT data FROM verifications"
                    " WHERE identity_id = $1 AND organization_id = $2",
                    identity_id,
                    organization_id or "",
                )
            return Verification.model_validate(_jsonb(data)) if data is not None else None

    async def put_verification(self, verification: Verification) -> Verification:
        verification = json_formed_record(verification)
        with self._values_withheld("a verification", "put_verification"):
            async with self._acquire() as conn:
                await conn.execute(
                    "INSERT INTO verifications (identity_id, organization_id, status, data)"
                    " VALUES ($1, $2, $3, $4)"
                    " ON CONFLICT (identity_id, organization_id)"
                    " DO UPDATE SET status = $3, data = $4",
                    verification.identity_id,
                    verification.organization_id or "",
                    str(verification.status),
                    verification.model_dump(mode="json"),
                )
        return verification

    async def list_verifications_in_force(self) -> list[Verification]:
        async with self._acquire() as conn:
            rows = await conn.fetch(
                "SELECT data FROM verifications WHERE status = $1",
                str(VerificationStatus.VERIFIED),
            )
        verifications = [Verification.model_validate(_jsonb(row["data"])) for row in rows]
        return [v for v in verifications if v.expires_at is not None]

    async def create_verification_request(
        self, request: VerificationRequest
    ) -> VerificationRequest:
        request = json_formed_record(request)
        with self._values_withheld("a verification request", "create_verification_request"):
            async with self._acquire() as conn:
                await conn.execute(
                    "INSERT INTO verification_requests"
                    " (id, identity_id, organization_id, status, data)"
                    " VALUES ($1, $2, $3, $4, $5)",
                    request.id,
                    request.identity_id,
                    request.organization_id or "",
                    str(request.status),
                    request.model_dump(mode="json"),
                )
        return request

    async def get_verification_request(self, request_id: str) -> VerificationRequest | None:
        with self._values_withheld("a verification request"):
            async with self._acquire() as conn:
                data = await conn.fetchval(
                    "SELECT data FROM verification_requests WHERE id = $1", request_id
                )
            return VerificationRequest.model_validate(_jsonb(data)) if data is not None else None

    async def update_verification_request(
        self, request: VerificationRequest
    ) -> VerificationRequest:
        request = json_formed_record(request)
        with self._values_withheld("a verification request", "update_verification_request"):
            async with self._acquire() as conn:
                await conn.execute(
                    "UPDATE verification_requests SET status = $2, data = $3 WHERE id = $1",
                    request.id,
                    str(request.status),
                    request.model_dump(mode="json"),
                )
        return request

    # ── Task operations ──────────────────────────────────────────

    async def add_task(self, task: Task) -> Task:
        task = json_formed_record(task)
        with (
            self._values_withheld("a task", "add_task"),
            self._room_reference(task.room_id),
        ):
            async with self._acquire() as conn:
                await conn.execute(
                    "INSERT INTO tasks"
                    " (id, room_id, title, description, assigned_to, status, created_at, metadata)"
                    " VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
                    task.id,
                    task.room_id,
                    task.title,
                    task.description,
                    task.assigned_to,
                    task.status.value if hasattr(task.status, "value") else task.status,
                    task.created_at,
                    task.metadata,
                )
        return task

    async def get_task(self, task_id: str) -> Task | None:
        with self._values_withheld("a task"):
            async with self._acquire() as conn:
                row = await conn.fetchrow("SELECT * FROM tasks WHERE id = $1", task_id)
            if row is None:
                return None
            return _row_to_task(row)

    async def list_tasks(self, room_id: str, status: str | None = None) -> list[Task]:
        with self._values_withheld("a task"):
            if status is not None:
                async with self._acquire() as conn:
                    rows = await conn.fetch(
                        "SELECT * FROM tasks WHERE room_id = $1 AND status = $2",
                        room_id,
                        status,
                    )
            else:
                async with self._acquire() as conn:
                    rows = await conn.fetch(
                        "SELECT * FROM tasks WHERE room_id = $1",
                        room_id,
                    )
            return [_row_to_task(r) for r in rows]

    async def update_task(self, task: Task) -> Task:
        task = json_formed_record(task)
        with self._values_withheld("a task", "update_task"):
            async with self._acquire() as conn:
                updated = await conn.execute(
                    "UPDATE tasks SET title=$2, description=$3, assigned_to=$4,"
                    " status=$5, metadata=$6 WHERE id=$1",
                    task.id,
                    task.title,
                    task.description,
                    task.assigned_to,
                    task.status.value if hasattr(task.status, "value") else task.status,
                    task.metadata,
                )
        if updated == "UPDATE 0":
            raise TaskNotFoundError(task.id)
        return task

    # ── Observation operations ───────────────────────────────────

    async def add_observation(self, observation: Observation) -> Observation:
        observation = json_formed_record(observation)
        with (
            self._values_withheld("an observation", "add_observation"),
            self._room_reference(observation.room_id),
        ):
            async with self._acquire() as conn:
                await conn.execute(
                    "INSERT INTO observations"
                    " (id, room_id, channel_id, content, category, confidence,"
                    "  created_at, metadata)"
                    " VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
                    observation.id,
                    observation.room_id,
                    observation.channel_id,
                    observation.content,
                    observation.category,
                    observation.confidence,
                    observation.created_at,
                    observation.metadata,
                )
        return observation

    async def list_observations(self, room_id: str) -> list[Observation]:
        with self._values_withheld("an observation"):
            async with self._acquire() as conn:
                rows = await conn.fetch(
                    "SELECT * FROM observations WHERE room_id = $1",
                    room_id,
                )
            return [_row_to_observation(r) for r in rows]
