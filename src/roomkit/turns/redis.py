"""Legacy Redis imports for applications sharing Python connections."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers._shared.turns import RedisTurnBackend
except ModuleNotFoundError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers._shared",
        "roomkit_providers._shared.turns",
    }:
        raise
    raise ImportError(
        "These imports require roomkit-providers>=0.30.0. "
        "Run python -m pip install 'roomkit[redis]'."
    ) from exc

__all__ = ["RedisTurnBackend"]

_deprecate_provider_exports(
    globals(), {"RedisTurnBackend": "roomkit_providers.turns.RedisTurnBackend"}
)
