"""Delegate delivery to the optional email package."""

from __future__ import annotations

from roomkit.models.delivery import ProviderResult
from roomkit.models.event import RoomEvent
from roomkit.providers._native_delivery import delivery_event
from roomkit.providers.email.base import EmailProvider


class NativeEmailProvider(EmailProvider):
    """Delegate delivery and cleanup without exposing the native package at import time."""

    _delegate: EmailProvider

    async def send(
        self,
        event: RoomEvent,
        to: str,
        from_: str | None = None,
        subject: str | None = None,
    ) -> ProviderResult:
        """Deliver one event with the channel's current telemetry provider."""
        self._delegate._telemetry = self._telemetry
        return await self._delegate.send(delivery_event(event), to, from_, subject)

    async def close(self) -> None:
        """Release the native provider's resources."""
        await self._delegate.close()
