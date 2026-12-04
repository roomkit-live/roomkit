"""Twilio SMS provider — sends SMS via the Twilio REST API."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import httpx2

from roomkit.models.delivery import InboundMessage, ProviderResult
from roomkit.models.event import RoomEvent
from roomkit.providers._url_refusal import masking_url_refusal
from roomkit.providers.http_errors import final_refusal, handle_http_error, parse_twilio_error
from roomkit.providers.sms.base import SMSProvider
from roomkit.providers.sms.meta import (
    extract_media_urls,
    extract_text_body,
)
from roomkit.providers.twilio._signature import verify_twilio_signature
from roomkit.providers.twilio.config import TwilioConfig
from roomkit.providers.utils import http_timeout

if TYPE_CHECKING:
    from roomkit.telemetry.base import TelemetryProvider


class TwilioSMSProvider(SMSProvider):
    """SMS provider using the Twilio REST API."""

    # Set by the channel the provider serves (TransportChannel), or by the
    # Twilio WhatsApp provider that sends through this one.
    _telemetry: TelemetryProvider | None = None

    def __init__(self, config: TwilioConfig) -> None:
        self._config = config
        self._client: httpx2.AsyncClient = masking_url_refusal(
            lambda: httpx2.AsyncClient(timeout=http_timeout(config))
        )

    @property
    def from_number(self) -> str:
        return self._config.from_number

    async def send(self, event: RoomEvent, to: str, from_: str | None = None) -> ProviderResult:
        content = event.content
        body = extract_text_body(content)
        media_urls = extract_media_urls(content)

        if not body and not media_urls:
            return final_refusal("empty_message", result_cls=ProviderResult)

        from_number = from_ or self._config.from_number

        # Twilio uses HTTP Basic auth
        auth = (self._config.account_sid, self._config.auth_token.get_secret_value())

        # Twilio expects form-encoded data
        data: dict[str, str] = {
            "To": to,
        }

        if body:
            data["Body"] = body

        # Add media URLs (Twilio supports up to 10)
        for i, url in enumerate(media_urls[:10]):
            data[f"MediaUrl{i}"] = url

        # Use MessagingServiceSid if provided, otherwise use From number
        if self._config.messaging_service_sid:
            data["MessagingServiceSid"] = self._config.messaging_service_sid
        else:
            data["From"] = from_number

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
                attributes={"provider": "TwilioSMSProvider"},
            )
        except (
            httpx2.TimeoutException,
            httpx2.HTTPStatusError,
            httpx2.HTTPError,
        ) as exc:
            return handle_http_error(exc, httpx2, parse_400=parse_twilio_error)

        return ProviderResult(
            success=True,
            provider_message_id=response_data.get("sid"),
        )

    def verify_signature(
        self,
        payload: bytes,
        signature: str,
        timestamp: str | None = None,
        url: str | None = None,
    ) -> bool:
        """Verify a Twilio webhook signature using HMAC-SHA1.

        Args:
            payload: Raw request body bytes (form-encoded).
            signature: Value of the ``X-Twilio-Signature`` header.
            timestamp: Not used by Twilio (included for interface compatibility).
            url: The full URL that Twilio called (required for verification).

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


def parse_twilio_webhook(
    payload: dict[str, Any],
    channel_id: str,
) -> InboundMessage:
    """Convert a Twilio SMS webhook POST body into an InboundMessage.

    Note: Twilio sends webhooks as form-encoded data. Convert to dict first:
        payload = dict(await request.form())

    Verify ``X-Twilio-Signature`` with :meth:`TwilioSMSProvider.verify_signature`
    before calling this. The endpoint is public; the signature is what makes
    the sender's identity a fact rather than a claim.
    """
    from roomkit.providers.twilio.webhook import parse_twilio_payload

    return parse_twilio_payload(
        payload,
        channel_id,
        extra_metadata={
            "from_city": payload.get("FromCity"),
            "from_state": payload.get("FromState"),
            "from_country": payload.get("FromCountry"),
        },
    )
