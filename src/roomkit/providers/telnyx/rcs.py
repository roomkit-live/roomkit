"""Telnyx RCS provider — sends RCS messages via the Telnyx REST API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, SecretStr, field_validator

from roomkit.models.delivery import InboundMessage
from roomkit.providers._native_delivery import delivery_module, messaging_provider
from roomkit.providers.rcs._native import NativeRCSProvider
from roomkit.providers.url_safety import validate_api_base_url
from roomkit.providers.utils import KEEP_SECRETS_OUT_OF_ERRORS


class TelnyxRCSConfig(BaseModel):
    """Telnyx RCS provider configuration.

    Attributes:
        api_key: Telnyx API key (v2 key starting with KEY...).
        agent_id: RCS agent ID (obtained after agent onboarding/brand approval).
        messaging_profile_id: Optional messaging profile ID for webhooks.
        timeout: HTTP request timeout in seconds.
        connect_timeout: TCP connect timeout in seconds, kept apart from
            ``timeout`` so a host that no longer accepts connections is given
            up on in seconds rather than after the read budget.
    """

    model_config = KEEP_SECRETS_OUT_OF_ERRORS

    api_key: SecretStr
    agent_id: str
    messaging_profile_id: str | None = None
    timeout: float = 10.0
    connect_timeout: float = 5.0
    api_base_url: str = "https://api.telnyx.com"
    """Telnyx's API host; another one must be HTTPS, or HTTP on this machine only."""

    @field_validator("api_base_url")
    @classmethod
    def _secure_api_base_url(cls, value: str) -> str:
        return validate_api_base_url(value)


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
    return delivery_module("rcs", "telnyx", "Telnyx").parse_telnyx_rcs_webhook(
        payload, channel_id, strict=strict
    )
