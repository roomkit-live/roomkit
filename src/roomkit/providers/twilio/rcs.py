"""Twilio RCS provider — sends RCS messages via the Twilio REST API."""

from __future__ import annotations

from typing import Any

from roomkit._provider_migration import require_vendor_package
from roomkit.models.delivery import InboundMessage
from roomkit.providers._native_delivery import messaging_provider
from roomkit.providers.rcs._native import NativeRCSProvider, parse_native_rcs

with require_vendor_package():
    from roomkit_providers.rcs.twilio import TwilioRCSConfig as TwilioRCSConfig


class TwilioRCSProvider(NativeRCSProvider):
    """RCS via the optional roomkit-providers package.

    Settings are read at construction. Rebuild after a key rotation.

    Twilio RCS uses the same Messages API as SMS, but requires an RCS-enabled
    Messaging Service. When the recipient doesn't support RCS, Twilio can
    automatically fall back to SMS (unless disabled via fallback=False).
    Use the status callback for the channel actually used.
    """

    def __init__(self, config: TwilioRCSConfig) -> None:
        self._delegate = messaging_provider("rcs", "Twilio", TwilioRCSConfig, config)

    def verify_signature(
        self,
        payload: bytes,
        signature: str,
        timestamp: str | None = None,
        url: str | None = None,
    ) -> bool:
        """Verify the raw webhook body against its exact public URL."""
        return self._delegate.verify_signature(payload, signature, timestamp, url=url)


def parse_twilio_rcs_webhook(
    payload: dict[str, Any],
    channel_id: str,
) -> InboundMessage:
    """Read a verified Twilio RCS webhook from its decoded form fields."""
    return parse_native_rcs("Twilio", payload, channel_id)
