"""Persistent delivery backend for RoomKit."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.delivery.base import DeliveryBackend, DeliveryItem, DeliveryItemStatus
from roomkit.delivery.memory import InMemoryDeliveryBackend
from roomkit.delivery.serialization import deserialize_strategy, serialize_strategy
from roomkit.delivery.worker import execute_delivery, run_worker_loop

__all__ = [
    "DeliveryBackend",
    "DeliveryItem",
    "DeliveryItemStatus",
    "InMemoryDeliveryBackend",
    "deserialize_strategy",
    "execute_delivery",
    "run_worker_loop",
    "serialize_strategy",
]

if TYPE_CHECKING:
    from roomkit.delivery.redis import RedisDeliveryBackend
else:
    __getattr__ = lazy_exports(__name__, {"RedisDeliveryBackend": "roomkit.delivery.redis"})

__all__ += ["RedisDeliveryBackend"]

_deprecate_provider_exports(
    globals(),
    {
        "RedisDeliveryBackend": "roomkit_providers.delivery.RedisDeliveryBackend",
    },
)
