"""Compatibility entry point for the native Facebook Messenger provider."""

from __future__ import annotations

from functools import partial

from roomkit.models.delivery import ProviderResult
from roomkit.models.event import RoomEvent
from roomkit.providers._native_delivery import delivery_event, delivery_module
from roomkit.providers.messenger.base import MessengerProvider
from roomkit.providers.messenger.config import MessengerConfig


class FacebookMessengerProvider(MessengerProvider):
    """Send messages through the optional roomkit-providers package.

    Configuration is read at construction. Rebuild the client after rotating
    a page token or app secret.
    """

    def __init__(self, config: MessengerConfig) -> None:
        module = delivery_module("messenger", "facebook", "Facebook Messenger")
        # The native client accepts exact config types. A subclass may have
        # additional fields that belong only to the application.
        fields = {name: getattr(config, name) for name in MessengerConfig.model_fields}
        self._build = partial(module.FacebookMessenger, module.MessengerConfig(**fields))
        self._delegate = self._build()

    async def send(self, event: RoomEvent, to: str) -> ProviderResult:
        """Send the event to a page-scoped user ID."""
        if self._delegate is None:
            raise RuntimeError("Cannot send a request, as the client has been closed.")
        self._delegate._telemetry = getattr(self, "_telemetry", None)
        return await self._delegate.send(delivery_event(event), to)

    def verify_signature(self, payload: bytes, signature: str) -> bool:
        """Verify X-Hub-Signature-256 on the original bytes using the app secret."""
        # Signature checks remain available after close without reopening delivery.
        verifier = self._delegate if self._delegate is not None else self._build()
        return verifier.verify_signature(payload, signature)

    async def close(self) -> None:
        """Release the native client."""
        delegate, self._delegate = self._delegate, None
        if delegate is not None:
            await delegate.close()
