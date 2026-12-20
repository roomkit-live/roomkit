"""Compatibility entry points for Telnyx SMS."""

from __future__ import annotations

from typing import Any

from roomkit.models.delivery import InboundMessage
from roomkit.providers._native_delivery import delivery_module
from roomkit.providers.sms._native import NativeSMSProvider
from roomkit.providers.telnyx.config import TelnyxConfig


class TelnyxSMSProvider(NativeSMSProvider):
    """Send SMS and MMS through the optional roomkit-providers package.

    Settings are read at construction. Rebuild after a key rotation.
    """

    def __init__(self, config: TelnyxConfig, public_key: str | None = None) -> None:
        self._build("Telnyx", TelnyxConfig, config, public_key=public_key)

    def verify_signature(
        self,
        payload: bytes,
        signature: str,
        timestamp: str | None = None,
        *,
        tolerance_seconds: int = 300,
    ) -> bool:
        """Verify a Telnyx webhook using the configured provider."""
        return self._delegate.verify_signature(
            payload, signature, timestamp, tolerance_seconds=tolerance_seconds
        )


def parse_telnyx_webhook(
    payload: dict[str, Any], channel_id: str, *, strict: bool = True
) -> InboundMessage:
    """Read a verified Telnyx webhook as an inbound RoomKit message."""
    return delivery_module("sms", "telnyx", "Telnyx").parse_telnyx_webhook(
        payload, channel_id, strict=strict
    )
