"""Conversation storage backends."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.store import written
from roomkit.store.base import ConversationStore
from roomkit.store.memory import InMemoryStore

if TYPE_CHECKING:
    from roomkit.store.postgres import PostgresSchemaError, PostgresStore
    from roomkit.store.postgres_lock import PostgresAdvisoryLockManager
    from roomkit.store.postgres_schema import SCHEMA as POSTGRES_SCHEMA
    from roomkit.store.postgres_schema import SCHEMA_VERSION as POSTGRES_SCHEMA_VERSION
    from roomkit.store.sqlite import SQLiteSchemaError, SQLiteStore
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "PostgresStore": "roomkit.store.postgres",
            "PostgresSchemaError": "roomkit.store.postgres",
            "PostgresAdvisoryLockManager": "roomkit.store.postgres_lock",
            "POSTGRES_SCHEMA": "roomkit.store.postgres_schema:SCHEMA",
            "POSTGRES_SCHEMA_VERSION": "roomkit.store.postgres_schema:SCHEMA_VERSION",
            "SQLiteSchemaError": "roomkit.store.sqlite",
            "SQLiteStore": "roomkit.store.sqlite",
        },
    )

__all__ = [
    "ConversationStore",
    "InMemoryStore",
    "POSTGRES_SCHEMA",
    "POSTGRES_SCHEMA_VERSION",
    "PostgresAdvisoryLockManager",
    "PostgresSchemaError",
    "PostgresStore",
    "SQLiteSchemaError",
    "SQLiteStore",
    "written",
]

_deprecate_provider_exports(
    globals(),
    {
        "PostgresAdvisoryLockManager": "roomkit_providers.store.PostgresAdvisoryLockManager",
        "PostgresSchemaError": "roomkit_providers.store.PostgresSchemaError",
        "PostgresStore": "roomkit_providers.store.PostgresStore",
        "SQLiteSchemaError": "roomkit_providers.store.SQLiteSchemaError",
        "SQLiteStore": "roomkit_providers.store.SQLiteStore",
    },
)
