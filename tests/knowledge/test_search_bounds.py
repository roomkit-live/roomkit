"""A knowledge source's search refuses a negative limit before anything is
read, as a store's read refuses one (RMK-2582, RMK-2586)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from roomkit.knowledge.base import KnowledgeResult
from roomkit.knowledge.mock import MockKnowledgeSource
from roomkit.knowledge.postgres import PostgresKnowledgeSource


async def test_the_mock_source_refuses_a_negative_limit() -> None:
    """It sliced with it: every result but the last."""
    results = [KnowledgeResult(content=f"doc {n}", score=1.0, source="mock") for n in range(3)]
    source = MockKnowledgeSource(results=results)

    with pytest.raises(ValueError) as refused:
        await source.search("q", limit=-1)

    assert str(refused.value) == "limit must not be negative, got -1"


async def test_the_postgres_source_refuses_a_negative_limit_before_a_connection() -> None:
    """It sent it to the database, whose refusal came in a write's words:
    "a document holds a value the database refuses (2201W)"."""
    pool = MagicMock()
    source = PostgresKnowledgeSource(pool=pool)

    with pytest.raises(ValueError) as refused:
        await source.search("q", limit=-1)

    assert str(refused.value) == "limit must not be negative, got -1"
    pool.acquire.assert_not_called()
