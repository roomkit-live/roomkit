"""Twilio RCS provider — sends RCS messages via the Twilio REST API."""

from __future__ import annotations

import time
from typing import Any

import httpx2
from pydantic import BaseModel, SecretStr, field_validator

from roomkit.core._max_length import _cut
from roomkit.models.delivery import InboundMessage
from roomkit.models.event import RoomEvent
from roomkit.providers._url_refusal import masking_url_refusal
from roomkit.providers.http_errors import final_refusal, handle_http_error, parse_twilio_error
from roomkit.providers.rcs.base import RCSDeliveryResult, RCSProvider
from roomkit.providers.sms.meta import (
    extract_media_urls,
    extract_text_body,
)
from roomkit.providers.twilio._signature import verify_twilio_signature
from roomkit.providers.url_safety import validate_api_base_url
from roomkit.providers.utils import KEEP_SECRETS_OUT_OF_ERRORS, http_timeout

_BODY_LIMIT = 1600
"""The most characters Twilio takes of a message's body."""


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


class TwilioRCSProvider(RCSProvider):
    """RCS provider using the Twilio REST API.

    Twilio RCS uses the same Messages API as SMS, but requires an RCS-enabled
    Messaging Service. When the recipient doesn't support RCS, Twilio can
    automatically fall back to SMS (unless disabled via fallback=False).
    """

    def __init__(self, config: TwilioRCSConfig) -> None:
        self._config = config
        self._client: httpx2.AsyncClient = masking_url_refusal(
            lambda: httpx2.AsyncClient(timeout=http_timeout(config))
        )

    @property
    def sender_id(self) -> str:
        return self._config.messaging_service_sid

    async def send(
        self,
        event: RoomEvent,
        to: str,
        *,
        fallback: bool = True,
    ) -> RCSDeliveryResult:
        """Send an RCS message via Twilio.

        Args:
            event: The room event containing the message content.
            to: Recipient phone number (E.164 format).
            fallback: If True, allow SMS fallback. If False, RCS only.

        Returns:
            Result with delivery info including channel used. The body is
            cut by RFC §6.6's rule (the ``...`` marker) to the 1600
            characters Twilio takes of it.
        """
        content = event.content
        body = _cut(extract_text_body(content), _BODY_LIMIT)
        media_urls = extract_media_urls(content)

        if not body and not media_urls:
            return final_refusal("empty_message", result_cls=RCSDeliveryResult)

        auth = (self._config.account_sid, self._config.auth_token.get_secret_value())

        # Twilio expects form-encoded data
        data: dict[str, str] = {
            "MessagingServiceSid": self._config.messaging_service_sid,
        }

        # For RCS-only (no fallback), prefix "to" with "rcs:"
        if fallback:
            data["To"] = to
        else:
            data["To"] = f"rcs:{to}"

        if body:
            data["Body"] = body

        # Add media URLs (Twilio supports up to 10)
        for i, url in enumerate(media_urls[:10]):
            data[f"MediaUrl{i}"] = url

        try:
            t0 = time.monotonic()
            resp = await self._client.post(
                self._config.api_url,
                auth=auth,
                data=data,
            )
            resp.raise_for_status()
            send_ms = (time.monotonic() - t0) * 1000
            response_data = resp.json()

            from roomkit.telemetry.noop import NoopTelemetryProvider

            _tel = getattr(self, "_telemetry", None) or NoopTelemetryProvider()
            _tel.record_metric(
                "roomkit.delivery.send_ms",
                send_ms,
                unit="ms",
                attributes={"provider": "TwilioRCSProvider"},
            )
        except (
            httpx2.TimeoutException,
            httpx2.HTTPStatusError,
            httpx2.HTTPError,
        ) as exc:
            return handle_http_error(  # ty: ignore[invalid-return-type]
                exc,
                httpx2,
                parse_400=parse_twilio_error,
                result_cls=RCSDeliveryResult,
            )

        # Twilio returns the channel used in the response
        # For now, we assume RCS unless we detect fallback from status callback
        return RCSDeliveryResult(
            success=True,
            provider_message_id=response_data.get("sid"),
            channel_used="rcs",
            fallback=False,
        )

    def verify_signature(
        self,
        payload: bytes,
        signature: str,
        timestamp: str | None = None,
        url: str | None = None,
    ) -> bool:
        """Verify a Twilio webhook signature using HMAC-SHA1.

        RCS webhooks arrive from the same Messages API as SMS and are signed
        identically, so this is the same check the SMS provider runs. It was
        missing here, which meant an RCS webhook endpoint had no way to
        establish that Twilio sent it — the inherited method raised
        ``NotImplementedError``.

        Args:
            payload: Raw request body bytes (form-encoded).
            signature: Value of the ``X-Twilio-Signature`` header.
            timestamp: Not used by Twilio (interface compatibility).
            url: The exact public URL Twilio called. Required — it is part of
                the signed string.

        Returns:
            True if the signature is valid, False otherwise.
        """
        return verify_twilio_signature(
            payload,
            signature,
            auth_token=self._config.auth_token.get_secret_value(),
            url=url,
        )

    async def close(self) -> None:
        await self._client.aclose()


def parse_twilio_rcs_webhook(
    payload: dict[str, Any],
    channel_id: str,
) -> InboundMessage:
    """Convert a Twilio RCS webhook POST body into an InboundMessage.

    Note: Twilio sends webhooks as form-encoded data. Convert to dict first:
        payload = dict(await request.form())
    """
    from roomkit.providers.twilio.webhook import parse_twilio_payload

    return parse_twilio_payload(
        payload,
        channel_id,
        extra_metadata={
            "channel": payload.get("Channel", "rcs"),
            "messaging_service_sid": payload.get("MessagingServiceSid", ""),
        },
    )
