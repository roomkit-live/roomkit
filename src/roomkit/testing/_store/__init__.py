"""Checks for external stores, grouped like the Rust store contract."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from roomkit.store.base import ConversationStore

from . import (
    changes,
    deletions,
    events,
    identities,
    kept_texts,
    members,
    rewrites,
    rooms,
    routing,
    timeline,
)


async def check_conversation_store(open_store: Callable[[], Awaitable[ConversationStore]]) -> None:
    """Check a conversation store against the shared store contract (RFC §14).

    Supply an async factory returning a fresh, initialized, empty test store
    on every call. The checks write and delete records using fixed identifiers.
    Use a separate file or database schema for each call. The checker awaits
    each store's close method even on failure.

    Raises:
        AssertionError: When a check reads an unexpected value or an operation
            succeeds that the store must refuse. Unexpected exceptions propagate
            with the name of the failing check.
    """
    for group in (
        rooms,
        events,
        changes,
        deletions,
        rewrites,
        timeline,
        members,
        identities,
        routing,
        kept_texts,
    ):
        for check in group.CHECKS:
            store = await open_store()
            try:
                await check(store)
            except Exception as error:
                name = getattr(check, "__name__", "unknown check")
                error.add_note(f"Store contract: {group.__name__}.{name}")
                raise
            finally:
                await store.close()
