"""Hold a real competing write lock without loading two SQLite engines on one file."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path


@asynccontextmanager
async def competing_writer(path: Path) -> AsyncIterator[None]:
    """Wait until the other process has the lock. Closing stdin rolls it back."""
    writer = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        __file__,
        str(path),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )
    assert writer.stdin and writer.stdout
    try:
        assert await asyncio.wait_for(writer.stdout.readline(), 5) == b"locked\n"
        yield
    finally:
        writer.stdin.close()
        assert await asyncio.wait_for(writer.wait(), 5) == 0


if __name__ == "__main__":
    import sqlite3

    db = sqlite3.connect(sys.argv[1], isolation_level=None)
    try:
        db.execute("BEGIN IMMEDIATE")
        print("locked", flush=True)
        sys.stdin.read()
    finally:
        db.close()
