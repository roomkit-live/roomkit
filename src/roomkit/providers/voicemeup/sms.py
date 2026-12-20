"""Compatibility entry points for VoiceMeUp SMS."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from roomkit.models.delivery import InboundMessage
from roomkit.providers.sms._native import NativeSMSProvider
from roomkit.providers.voicemeup.config import VoiceMeUpConfig


class VoiceMeUpSMSProvider(NativeSMSProvider):
    """Send SMS and MMS through the optional roomkit-providers package.

    Settings are read at construction. Rebuild after a key rotation.
    """

    def __init__(self, config: VoiceMeUpConfig) -> None:
        self._build("VoiceMeUp", VoiceMeUpConfig, config)

    def configure_mms(
        self,
        *,
        timeout_seconds: float = 5.0,
        on_timeout: Callable[[InboundMessage], Awaitable[None] | None] | None = None,
    ) -> None:
        """Configure the wait and callback for a split MMS missing its second part."""
        self._delegate.configure_mms(timeout_seconds=timeout_seconds, on_timeout=on_timeout)

    def parse_inbound(self, payload: dict[str, Any], channel_id: str) -> InboundMessage | None:
        """Read one webhook, returning None while waiting for the remaining MMS part."""
        return self._delegate.parse_inbound(payload, channel_id)
