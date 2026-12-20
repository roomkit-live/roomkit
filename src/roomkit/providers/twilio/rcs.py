"""Twilio RCS provider — sends RCS messages via the Twilio REST API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, SecretStr, field_validator

from roomkit.models.delivery import InboundMessage
from roomkit.providers._native_delivery import delivery_module, messaging_provider
from roomkit.providers.rcs._native import NativeRCSProvider
from roomkit.providers.url_safety import validate_api_base_url
from roomkit.providers.utils import KEEP_SECRETS_OUT_OF_ERRORS


class TwilioRCSConfig(BaseModel):
    """Twilio RCS provider configuration."""

    model_config = KEEP_SECRETS_OUT_OF_ERRORS

    account_sid: str
    auth_token: SecretStr
    messaging_service_sid: str  # Required for RCS (must be RCS-enabled)
    timeout: float = 10.0
    connect_timeout: float = 5.0
    """TCP connect timeout in seconds, separate from the request ``timeout``."""
    api_base_url: str = "https://api.twilio.com"
    """Twilio's REST host; another one must be HTTPS, or HTTP on this machine only."""

    @field_validator("api_base_url")
    @classmethod
    def _secure_api_base_url(cls, value: str) -> str:
        return validate_api_base_url(value)

    @property
    def api_url(self) -> str:
        return f"{self.api_base_url}/2010-04-01/Accounts/{self.account_sid}/Messages.json"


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
    return delivery_module("rcs", "twilio", "Twilio").parse_twilio_rcs_webhook(payload, channel_id)
