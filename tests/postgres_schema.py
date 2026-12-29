"""Isolate PostgreSQL contract tests in temporary schemas."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from uuid import uuid4

from roomkit_providers._shared.postgres import _MIGRATION_LOCK_KEY


def _in_schema(dsn: str, schema: str) -> str:
    """*dsn* with its sessions writing to *schema*."""
    separator = "&" if "?" in dsn else "?"
    return f"{dsn}{separator}options=-csearch_path%3D{schema}"


@asynccontextmanager
async def fresh_schema(dsn: str) -> AsyncGenerator[str, None]:
    """The connection string of a schema of the case's own, created before the
    case and dropped after it."""
    import asyncpg

    name = f"rk_case_{uuid4().hex}"
    conn = await asyncpg.connect(dsn)
    try:
        await conn.execute(f"CREATE SCHEMA {name}")
    finally:
        await conn.close()
    try:
        yield _in_schema(dsn, name)
    finally:
        conn = await asyncpg.connect(dsn)
        try:
            # Under the lock PostgresStore.init() takes first: init reads
            # catalogs a concurrent DROP makes it fail on.
            async with conn.transaction():
                await conn.execute("SELECT pg_advisory_xact_lock($1)", _MIGRATION_LOCK_KEY)
                await conn.execute(f"DROP SCHEMA {name} CASCADE")
        finally:
            await conn.close()
