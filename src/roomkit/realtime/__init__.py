"""Realtime backend for ephemeral events."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.realtime.base import (
    EphemeralCallback,
    EphemeralEvent,
    EphemeralEventType,
    RealtimeBackend,
)
from roomkit.realtime.memory import InMemoryRealtime

__all__ = [
    "EphemeralCallback",
    "EphemeralEvent",
    "EphemeralEventType",
    "InMemoryRealtime",
    "RealtimeBackend",
]

# RedisRealtimeBackend requires redis>=5.0.1 (optional dep).
# Import fails cleanly at construction time if redis is absent.
try:
    from roomkit.realtime.redis import RedisRealtimeBackend

    __all__ += ["RedisRealtimeBackend"]
except ImportError:
    pass

_deprecate_provider_exports(
    globals(),
    {
        "RedisRealtimeBackend": "roomkit_providers.realtime.RedisRealtimeBackend",
    },
)
