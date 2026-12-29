"""Legacy Postgres imports for applications sharing Python connections."""

from __future__ import annotations

try:
    from roomkit_providers._shared.postgres_schema import (
        SCHEMA,
        SCHEMA_VERSION,
        V1_DETECT,
        V1_TABLES,
        V1_TO_V2_DROP,
    )
except ModuleNotFoundError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers._shared",
        "roomkit_providers._shared.postgres_schema",
    }:
        raise
    raise ImportError(
        "These imports require roomkit-providers>=0.30.0. "
        "Run python -m pip install 'roomkit[postgres]'."
    ) from exc

__all__ = ["SCHEMA", "SCHEMA_VERSION", "V1_TABLES", "V1_DETECT", "V1_TO_V2_DROP"]
