"""Legacy Postgres imports for applications sharing Python connections."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers._shared.postgres import PostgresSchemaError, PostgresStore
except ModuleNotFoundError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers._shared",
        "roomkit_providers._shared.postgres",
    }:
        raise
    raise ImportError(
        "These imports require roomkit-providers>=0.30.0. "
        "Run python -m pip install 'roomkit[postgres]'."
    ) from exc

__all__ = ["PostgresSchemaError", "PostgresStore"]

_deprecate_provider_exports(
    globals(),
    {
        "PostgresSchemaError": "roomkit_providers.store.PostgresSchemaError",
        "PostgresStore": "roomkit_providers.store.PostgresStore",
    },
)
