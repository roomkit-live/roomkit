"""Realtime backend for ephemeral events."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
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

if TYPE_CHECKING:
    from roomkit.realtime.redis import RedisRealtimeBackend
else:
    __getattr__ = lazy_exports(__name__, {"RedisRealtimeBackend": "roomkit.realtime.redis"})

__all__ += ["RedisRealtimeBackend"]

_deprecate_provider_exports(
    globals(),
    {
        "RedisRealtimeBackend": "roomkit_providers.realtime.RedisRealtimeBackend",
    },
)
