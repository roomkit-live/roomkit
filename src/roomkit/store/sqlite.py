"""Compatibility imports for the native SQLite store.

Upgrade files on schemas 1 through 11 with RoomKit 0.126.0 first.
"""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.store import SQLiteSchemaError, SQLiteStore
except ModuleNotFoundError as exc:
    if exc.name not in {"roomkit_providers", "roomkit_providers.store"}:
        raise
    raise ImportError(
        "SQLiteStore requires roomkit-providers>=0.7.0. "
        "Run python -m pip install 'roomkit-providers>=0.7.0'. "
        "Upgrade SQLite schemas 1 through 11 with RoomKit 0.126.0 first."
    ) from exc

__all__ = ["SQLiteSchemaError", "SQLiteStore"]

_deprecate_provider_exports(
    globals(),
    {
        "SQLiteSchemaError": "roomkit_providers.store.SQLiteSchemaError",
        "SQLiteStore": "roomkit_providers.store.SQLiteStore",
    },
)
