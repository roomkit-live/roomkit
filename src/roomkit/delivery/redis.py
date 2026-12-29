"""Legacy Redis imports for applications sharing Python connections."""

from __future__ import annotations

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers._shared.delivery import RedisDeliveryBackend
except ModuleNotFoundError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers._shared",
        "roomkit_providers._shared.delivery",
    }:
        raise
    raise ImportError(
        "These imports require roomkit-providers>=0.30.0. "
        "Run python -m pip install 'roomkit[redis]'."
    ) from exc

__all__ = ["RedisDeliveryBackend"]

_deprecate_provider_exports(
    globals(), {"RedisDeliveryBackend": "roomkit_providers.delivery.RedisDeliveryBackend"}
)
