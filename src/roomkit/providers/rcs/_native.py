"""Compatibility for the SDK's RCS providers."""

from __future__ import annotations

from typing import Any

from roomkit.models.event import RoomEvent
from roomkit.providers._native_delivery import delivery_event
from roomkit.providers.rcs.base import RCSDeliveryResult, RCSProvider


class NativeRCSProvider(RCSProvider):
    """Keep the SDK contract while the optional binding owns the connection."""

    _delegate: Any

    @property
    def sender_id(self) -> str:
        """Return the sender configured when the provider was built."""
        return self._delegate.sender_id

    @property
    def supports_fallback(self) -> bool:
        """Whether the provider can fall back to SMS."""
        return self._delegate.supports_fallback

    async def send(self, event: RoomEvent, to: str, *, fallback: bool = True) -> RCSDeliveryResult:
        """Send the message and report the channel returned by the provider.

        Twilio prefixes the destination with ``rcs:`` for RCS-only delivery.
        The current Telnyx endpoint does not enforce ``fallback=False``.
        """
        self._delegate._telemetry = getattr(self, "_telemetry", None)
        return await self._delegate.send(delivery_event(event), to, fallback=fallback)

    async def check_capability(self, phone_number: str) -> bool:
        """Query the phone's RCS capability where the vendor supports this."""
        return await self._delegate.check_capability(phone_number)

    async def close(self) -> None:
        """Release the native client."""
        await self._delegate.close()
