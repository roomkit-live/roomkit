"""Shared delivery for the SDK's optional email providers."""

from __future__ import annotations

from importlib import import_module
from types import ModuleType

from roomkit.models.delivery import ProviderResult
from roomkit.models.event import ChannelData, RoomEvent
from roomkit.providers.email.base import EmailProvider


def email_module(vendor: str, label: str) -> ModuleType:
    """Resolve the optional binding after the SDK configuration is importable.

    The 0.2.0 wheel itself imports the configuration from the SDK.
    """
    path = f"roomkit_providers.email.{vendor}"
    try:
        return import_module(path)
    except ModuleNotFoundError as exc:
        if exc.name not in {"roomkit_providers", "roomkit_providers.email", path}:
            raise
        raise ImportError(
            f"{label} requires roomkit-providers. Run pip install 'roomkit-providers>=0.2.0'."
        ) from exc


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
        # The binding serializes a whole event. Only its content is rendered.
        # Direct callers may attach arbitrary Python objects or raw bytes.
        message = event.model_copy(
            update={
                "source": event.source.model_copy(update={"raw_payload": {}}),
                "metadata": {},
                "channel_data": ChannelData(),
                "delivery_results": {},
            }
        )
        return await self._delegate.send(message, to, from_, subject)

    async def close(self) -> None:
        """Release the native provider's resources."""
        await self._delegate.close()
