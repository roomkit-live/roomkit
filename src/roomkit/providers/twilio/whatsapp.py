"""Compatibility entry points for Twilio WhatsApp."""

from __future__ import annotations

from typing import Any

from roomkit.models.delivery import InboundMessage, ProviderResult
from roomkit.models.event import RoomEvent
from roomkit.providers._native_delivery import delivery_event, delivery_module
from roomkit.providers.twilio.config import TwilioConfig
from roomkit.providers.whatsapp.base import WhatsAppProvider


class TwilioWhatsAppProvider(WhatsAppProvider):
    """Use the Twilio WhatsApp client from roomkit-providers."""

    def __init__(self, config: TwilioConfig) -> None:
        module = delivery_module("whatsapp", "twilio", "Twilio WhatsApp")
        fields = {key: getattr(config, key) for key in TwilioConfig.model_fields}
        self._delegate = module.TwilioWhatsApp(module.TwilioConfig(**fields))

    @property
    def name(self) -> str:
        return self._delegate.name

    @property
    def from_number(self) -> str:
        return self._delegate.from_number

    async def send(self, event: RoomEvent, to: str) -> ProviderResult:
        self._delegate._telemetry = getattr(self, "_telemetry", None)
        return await self._delegate.send(delivery_event(event), to)

    def verify_signature(
        self, payload: bytes, signature: str, timestamp: str | None = None, url: str | None = None
    ) -> bool:
        """Verify the webhook against the public URL Twilio called."""
        return self._delegate.verify_signature(payload, signature, timestamp, url=url)

    async def close(self) -> None:
        await self._delegate.close()


def parse_twilio_whatsapp_webhook(payload: dict[str, Any], channel_id: str) -> InboundMessage:
    """Read a verified Twilio WhatsApp webhook."""
    module = delivery_module("whatsapp", "twilio", "Twilio WhatsApp")
    return module.parse_twilio_whatsapp_webhook(payload, channel_id)
