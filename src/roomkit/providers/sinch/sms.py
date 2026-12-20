"""Compatibility entry points for Sinch SMS."""

from __future__ import annotations

from typing import Any

from roomkit.models.delivery import InboundMessage
from roomkit.providers._native_delivery import delivery_module
from roomkit.providers.sinch.config import SinchConfig
from roomkit.providers.sms._native import NativeSMSProvider


class SinchSMSProvider(NativeSMSProvider):
    """Send SMS and MMS through the optional roomkit-providers package.

    Settings are read at construction. Rebuild after a key rotation.
    """

    def __init__(self, config: SinchConfig) -> None:
        self._build("Sinch", SinchConfig, config)


def parse_sinch_webhook(payload: dict[str, Any], channel_id: str) -> InboundMessage:
    """Read a verified Sinch webhook as an inbound RoomKit message."""
    return delivery_module("sms", "sinch", "Sinch").parse_sinch_webhook(payload, channel_id)
