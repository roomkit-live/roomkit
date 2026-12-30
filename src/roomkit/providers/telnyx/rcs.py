"""Telnyx RCS provider — sends RCS messages via the Telnyx REST API."""

from __future__ import annotations

from typing import Any

from roomkit._provider_migration import require_vendor_package
from roomkit.models.delivery import InboundMessage
from roomkit.providers._native_delivery import messaging_provider
from roomkit.providers.rcs._native import NativeRCSProvider, parse_native_rcs

with require_vendor_package():
    from roomkit_providers.rcs.telnyx import TelnyxRCSConfig as TelnyxRCSConfig


class TelnyxRCSProvider(NativeRCSProvider):
    """RCS via the optional roomkit-providers package.

    Settings are read at construction. Rebuild after a key rotation.

    Telnyx RCS uses the same /v2/messages endpoint as SMS, with the RCS
    agent_id as the sender. That endpoint takes no setting that holds a
    message to RCS, so ``send(fallback=False)`` is not enforced. The adapter
    treats a missing ``data.type`` or the exact value ``RCS`` as RCS. Other
    values map to SMS.

    Example:
        config = TelnyxRCSConfig(
            api_key="KEY...",
            agent_id="your-rcs-agent-id",
        )
        provider = TelnyxRCSProvider(config)
        result = await provider.send(event, to="+14155551234")
    """

    def __init__(self, config: TelnyxRCSConfig, public_key: str | None = None) -> None:
        self._delegate = messaging_provider(
            "rcs", "Telnyx", TelnyxRCSConfig, config, public_key=public_key
        )

    def verify_signature(
        self,
        payload: bytes,
        signature: str,
        timestamp: str | None = None,
        *,
        tolerance_seconds: int = 300,
    ) -> bool:
        """Verify the signed body and check the timestamp against the tolerance."""
        return self._delegate.verify_signature(
            payload, signature, timestamp, tolerance_seconds=tolerance_seconds
        )


def parse_telnyx_rcs_webhook(
    payload: dict[str, Any],
    channel_id: str,
    *,
    strict: bool = True,
) -> InboundMessage:
    """Read a verified Telnyx RCS payload. Strict mode rejects non-inbound events."""
    return parse_native_rcs("Telnyx", payload, channel_id, strict=strict)
