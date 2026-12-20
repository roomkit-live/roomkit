"""Compatibility entry points for Twilio SMS."""

from __future__ import annotations

from typing import Any

from roomkit.models.delivery import InboundMessage
from roomkit.providers._native_delivery import delivery_module
from roomkit.providers.sms._native import NativeSMSProvider
from roomkit.providers.twilio.config import TwilioConfig


class TwilioSMSProvider(NativeSMSProvider):
    """Send SMS and MMS through the optional roomkit-providers package.

    Settings are read at construction. Rebuild after a key rotation.
    """

    def __init__(self, config: TwilioConfig) -> None:
        self._build("Twilio", TwilioConfig, config)

    def verify_signature(
        self,
        payload: bytes,
        signature: str,
        timestamp: str | None = None,
        url: str | None = None,
    ) -> bool:
        """Verify a Twilio webhook using the configured provider."""
        return self._delegate.verify_signature(payload, signature, timestamp, url=url)


def parse_twilio_webhook(payload: dict[str, Any], channel_id: str) -> InboundMessage:
    """Read a verified Twilio webhook as an inbound RoomKit message."""
    return delivery_module("sms", "twilio", "Twilio").parse_twilio_webhook(payload, channel_id)
