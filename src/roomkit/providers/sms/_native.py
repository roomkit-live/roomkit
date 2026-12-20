"""Compatibility for the SDK's SMS providers."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from roomkit.models.delivery import ProviderResult
from roomkit.models.event import RoomEvent
from roomkit.providers._native_delivery import delivery_event, delivery_module
from roomkit.providers.sms.base import SMSProvider


class NativeSMSProvider(SMSProvider):
    """Share delivery and cleanup while keeping vendor-specific public signatures."""

    def _build(
        self, vendor: str, config_type: type[BaseModel], config: BaseModel, **options: Any
    ) -> None:
        module = delivery_module("sms", vendor.lower(), vendor)
        # The binding accepts exact config types. Subclasses may hold private app settings.
        fields = {name: getattr(config, name) for name in config_type.model_fields}
        settings = getattr(module, vendor + "Config")(**fields)
        self._delegate = getattr(module, vendor + "SMS")(settings, **options)

    @property
    def from_number(self) -> str:
        """Return the sender configured when this provider was built."""
        return self._delegate.from_number

    async def send(self, event: RoomEvent, to: str, from_: str | None = None) -> ProviderResult:
        """Send one message and record the channel's delivery metrics."""
        self._delegate._telemetry = self._telemetry
        return await self._delegate.send(delivery_event(event), to, from_)

    def verify_signature(
        self, payload: bytes, signature: str, timestamp: str | None = None
    ) -> bool:
        """Verify a signed webhook using the configured provider."""
        return self._delegate.verify_signature(payload, signature, timestamp)

    async def close(self) -> None:
        """Release the provider and its pending resources."""
        await self._delegate.close()
