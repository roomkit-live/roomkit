"""PostgreSQL full-text keyword search knowledge source.

Uses ``tsvector`` (keyword matching) for relevance-ranked retrieval
with no external dependencies beyond ``asyncpg``.  This is **not**
semantic vector search (pgvector) — it performs PostgreSQL full-text
search via ``plainto_tsquery`` and ``ts_rank_cd``.

Usage::

    from roomkit.knowledge import PostgresKnowledgeSource

    source = PostgresKnowledgeSource(dsn="postgresql://localhost/mydb")
    await source.init()

    await source.index("Refunds are available within 30 days.", metadata={"category": "faq"})

    results = await source.search("how do I get a refund?")
    # [KnowledgeResult(content="Refunds are available...", score=0.61, source="postgres")]
"""

from __future__ import annotations

import json
import logging
from typing import Any
from uuid import uuid4

from roomkit.knowledge.base import KnowledgeResult, KnowledgeSource
from roomkit.store._withheld import values_withheld
from roomkit.store.base import refuse_negative

logger = logging.getLogger("roomkit.knowledge.postgres")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS knowledge_documents (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    room_id TEXT,
    source TEXT NOT NULL DEFAULT '',
    metadata JSONB NOT NULL DEFAULT '{}',
    tsv tsvector,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_knowledge_tsv ON knowledge_documents USING GIN(tsv);
CREATE INDEX IF NOT EXISTS idx_knowledge_room ON knowledge_documents(room_id);
"""

_INSERT = """
INSERT INTO knowledge_documents (id, content, room_id, source, metadata, tsv)
VALUES ($1, $2, $3, $4, $5::text::jsonb, to_tsvector($6::regconfig, $2))
ON CONFLICT (id) DO UPDATE
    SET content = EXCLUDED.content,
        metadata = EXCLUDED.metadata,
        tsv = to_tsvector($6::regconfig, EXCLUDED.content);
"""

# The values a document's write sends, in their parameters' order: what a
# refusal of one names in place of the value.
_INSERT_COLUMNS = ("id", "content", "room_id", "source", "metadata", "language")

_SEARCH = """
SELECT content, source, metadata::text AS metadata,
       ts_rank_cd(tsv, query) AS score
FROM knowledge_documents, plainto_tsquery($2::regconfig, $1) query
WHERE tsv @@ query {room_filter}
ORDER BY score DESC
LIMIT $3;
"""

_SEARCH_ROOM = _SEARCH.format(room_filter="AND room_id = $4")
_SEARCH_ALL = _SEARCH.format(room_filter="")


class PostgresKnowledgeSource(KnowledgeSource):
    """Full-text keyword search via PostgreSQL ``tsvector``.

    Performs keyword matching (not semantic/vector similarity).  Stores
    documents with automatic ``tsvector`` indexing and provides
    relevance-ranked retrieval via ``ts_rank_cd``.  Supports room-scoped
    queries and arbitrary metadata.

    Parameters:
        dsn: PostgreSQL connection string.
        pool: Optional pre-created asyncpg pool (shared with PostgresStore).
        source_name: Human-readable source identifier included in results.
        language: PostgreSQL text search configuration (default ``english``),
            used to index and to search: ``french`` finds "chevaux" when
            asked for "cheval". :meth:`init` refuses a configuration the
            database does not have. A document keeps the configuration it
            was indexed with until it is indexed again.
    """

    def __init__(
        self,
        dsn: str | None = None,
        pool: Any = None,
        *,
        source_name: str = "postgres",
        language: str = "english",
    ) -> None:
        try:
            import asyncpg as _asyncpg
        except ImportError as exc:
            raise ImportError(
                "asyncpg is required for PostgresKnowledgeSource. "
                "Install it with: pip install roomkit[postgres]"
            ) from exc
        self._asyncpg = _asyncpg
        self._dsn = dsn
        self._pool = pool
        self._owns_pool = pool is None
        self._source_name = source_name
        self._language = language

    _acquire_timeout: float = 5.0

    @property
    def name(self) -> str:
        return f"PostgresKnowledgeSource({self._source_name})"

    async def init(self, min_size: int = 2, max_size: int = 10) -> None:
        """Create the connection pool (if needed) and ensure schema exists."""
        if self._pool is None:
            self._pool = await self._asyncpg.create_pool(
                self._dsn, min_size=min_size, max_size=max_size
            )
        async with self._acquire() as conn:
            await conn.execute(_SCHEMA)
            known = await self._language_known(conn)
        if not known:
            await self.close()  # the pool it owns, if any
            raise ValueError(f"PostgreSQL has no text search configuration {self._language!r}")

    async def _language_known(self, conn: Any) -> bool:
        try:
            await conn.fetchval("SELECT $1::regconfig::text", self._language)
        except self._asyncpg.UndefinedObjectError:
            return False
        return True

    async def search(
        self,
        query: str,
        *,
        room_id: str | None = None,
        limit: int = 5,
    ) -> list[KnowledgeResult]:
        """Search indexed documents using PostgreSQL full-text search.

        Raises:
            ValueError: the database refuses one of its values (a lone
                surrogate in the query or the room id): named by the
                document and the SQLSTATE, never the value, as the stores'
                reads refuse it (RFC §14.3); a negative *limit*, before
                anything is read, as by every read taking one.
        """
        refuse_negative(limit=limit)
        pool = self._ensure_pool()
        async with pool.acquire(timeout=self._acquire_timeout) as conn:
            with values_withheld("a document", self._asyncpg.DataError):
                if room_id:
                    rows = await conn.fetch(_SEARCH_ROOM, query, self._language, limit, room_id)
                else:
                    rows = await conn.fetch(_SEARCH_ALL, query, self._language, limit)
        return [
            KnowledgeResult(
                content=row["content"],
                score=float(row["score"]),
                source=row["source"] or self._source_name,
                metadata=(
                    json.loads(row["metadata"])
                    if isinstance(row["metadata"], str)
                    else dict(row["metadata"] or {})
                ),
            )
            for row in rows
        ]

    async def index(
        self,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Index a document for full-text search.

        Raises:
            ValueError: the database refuses one of its values (a NUL in a
                metadata text, a lone surrogate): named by its column where
                the driver names one, and the SQLSTATE, never the value, as
                the stores refuse it (RFC §14.3); nothing is written.
        """
        meta = metadata or {}
        doc_id = meta.get("event_id") or meta.get("id") or uuid4().hex
        room_id = meta.get("room_id")
        source = meta.get("source", self._source_name)

        pool = self._ensure_pool()
        async with pool.acquire(timeout=self._acquire_timeout) as conn:
            with values_withheld("a document", self._asyncpg.DataError, _INSERT_COLUMNS):
                await conn.execute(
                    _INSERT, doc_id, content, room_id, source, json.dumps(meta), self._language
                )

    async def close(self) -> None:
        """Release the connection pool if we own it."""
        if self._pool is not None and self._owns_pool:
            await self._pool.close()
            self._pool = None

    def _ensure_pool(self) -> Any:
        if self._pool is None:
            raise RuntimeError("PostgresKnowledgeSource.init() must be called before use")
        return self._pool

    def _acquire(self) -> Any:
        return self._ensure_pool().acquire(timeout=self._acquire_timeout)
