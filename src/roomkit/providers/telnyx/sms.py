"""Telnyx SMS provider — sends SMS via the Telnyx REST API."""

from __future__ import annotations

import time
from typing import Any

import httpx2

from roomkit.models.delivery import InboundMessage, ProviderResult
from roomkit.models.event import RoomEvent
from roomkit.providers._url_refusal import masking_url_refusal
from roomkit.providers.http_errors import final_refusal, handle_http_error, parse_telnyx_error
from roomkit.providers.sms._length import sms_cut
from roomkit.providers.sms.base import SMSProvider
from roomkit.providers.sms.meta import (
    build_inbound_content,
    extract_media_urls,
    extract_text_body,
)
from roomkit.providers.telnyx.config import TelnyxConfig
from roomkit.providers.utils import http_timeout

_GSM7_LIMIT = 1530
"""The most GSM-7 septets Telnyx takes of an SMS text."""

_UCS2_LIMIT = 670
"""The most UTF-16 code units Telnyx takes of an SMS text with a character
outside GSM-7."""


class TelnyxSMSProvider(SMSProvider):
    """SMS provider using the Telnyx REST API."""

    def __init__(self, config: TelnyxConfig, public_key: str | None = None) -> None:
        """Initialize the Telnyx SMS provider.

        Args:
            config: Telnyx configuration.
            public_key: Telnyx public key for webhook signature verification.
                Found in Mission Control Portal > Keys & Credentials > Public Key.
        """
        self._config = config
        self._public_key = public_key
        self._client: httpx2.AsyncClient = masking_url_refusal(
            lambda: httpx2.AsyncClient(timeout=http_timeout(config))
        )

    @property
    def from_number(self) -> str:
        return self._config.from_number

    async def send(self, event: RoomEvent, to: str, from_: str | None = None) -> ProviderResult:
        """Send *event* to *to* through Telnyx's ``/v2/messages``.

        An SMS's text is cut by RFC §6.6's rule (the ``...`` marker) to
        what Telnyx takes of it: 1530 GSM-7 septets, or 670 UTF-16 code
        units for a text sent in UCS-2. An MMS's text (a message with
        media), which Telnyx documents no limit for, goes as the channel
        cut it.
        """
        content = event.content
        media_urls = extract_media_urls(content)
        body = extract_text_body(content)
        if not media_urls:
            body = sms_cut(body, gsm7=_GSM7_LIMIT, ucs2=_UCS2_LIMIT)

        if not body and not media_urls:
            return final_refusal("empty_message", result_cls=ProviderResult)

        from_number = from_ or self._config.from_number

        headers = {
            "Authorization": f"Bearer {self._config.api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }

        payload: dict[str, Any] = {
            "from": from_number,
            "to": to,
        }

        if body:
            payload["text"] = body

        if media_urls:
            payload["media_urls"] = media_urls

        if self._config.messaging_profile_id:
            payload["messaging_profile_id"] = self._config.messaging_profile_id

        try:
            t0 = time.monotonic()
            resp = await self._client.post(
                f"{self._config.api_base_url}/v2/messages", headers=headers, json=payload
            )
            resp.raise_for_status()
            send_ms = (time.monotonic() - t0) * 1000
            data = resp.json()

            from roomkit.telemetry.noop import NoopTelemetryProvider

            _tel = getattr(self, "_telemetry", None) or NoopTelemetryProvider()
            _tel.record_metric(
                "roomkit.delivery.send_ms",
                send_ms,
                unit="ms",
                attributes={"provider": "TelnyxSMSProvider"},
            )
        except (
            httpx2.TimeoutException,
            httpx2.HTTPStatusError,
            httpx2.HTTPError,
        ) as exc:
            return handle_http_error(exc, httpx2, parse_400=parse_telnyx_error)

        return self._parse_response(data)

    @staticmethod
    def _parse_response(data: dict[str, Any]) -> ProviderResult:
        message_data = data.get("data", {})
        message_id = message_data.get("id")
        return ProviderResult(success=True, provider_message_id=message_id)

    async def close(self) -> None:
        await self._client.aclose()

    def verify_signature(
        self,
        payload: bytes,
        signature: str,
        timestamp: str | None = None,
        *,
        tolerance_seconds: int = 300,
    ) -> bool:
        """Verify a Telnyx webhook signature using Ed25519.

        Checks both the cryptographic signature and that ``timestamp``
        is within ``tolerance_seconds`` of the current clock — without
        the freshness check, a captured signed request can be replayed
        forever.

        Args:
            payload: Raw request body bytes.
            signature: Value of the ``Telnyx-Signature-Ed25519`` header.
            timestamp: Value of the ``Telnyx-Timestamp`` header.
            tolerance_seconds: Maximum allowed clock skew between
                ``timestamp`` and the current wall clock. Default 300s.

        Returns:
            True iff signature verifies AND timestamp is fresh.

        Raises:
            ValueError: If public_key was not provided to the constructor.
            ImportError: If PyNaCl is not installed.
        """
        if not self._public_key:
            raise ValueError(
                "public_key must be provided to TelnyxSMSProvider for signature verification"
            )
        from roomkit.providers.telnyx._signature import verify_telnyx_signature

        return verify_telnyx_signature(
            payload=payload,
            signature=signature,
            timestamp=timestamp,
            public_key=self._public_key,
            tolerance_seconds=tolerance_seconds,
        )


def _is_telnyx_inbound(payload: dict[str, Any]) -> bool:
    """Check if a Telnyx webhook is an inbound message (internal use)."""
    event_data = payload.get("data", {})
    event_type = str(event_data.get("event_type", ""))
    direction = str(event_data.get("payload", {}).get("direction", ""))

    return event_type == "message.received" and direction == "inbound"


def parse_telnyx_webhook(
    payload: dict[str, Any],
    channel_id: str,
    *,
    strict: bool = True,
) -> InboundMessage:
    """Convert a Telnyx webhook POST body into an InboundMessage.

    Args:
        payload: The Telnyx webhook POST body as a dictionary.
        channel_id: The channel ID to associate with the message.
        strict: If True (default), raises ValueError for non-inbound webhooks.
            Set to False to skip validation (not recommended).

    Returns:
        An InboundMessage ready for process_inbound().

    Raises:
        ValueError: If strict=True and the webhook is not an inbound message.

    Example:
        Recommended: Use extract_sms_meta() for generic handling::

            from roomkit.providers.sms import extract_sms_meta

            @app.post("/webhooks/sms/{provider}")
            async def sms_webhook(provider: str, payload: dict):
                meta = extract_sms_meta(provider, payload)
                if meta.is_inbound:
                    await kit.process_inbound(meta.to_inbound("sms"))
                elif meta.is_status:
                    await kit.process_delivery_status(meta.to_status())
                return {"ok": True}

    Verify ``telnyx-signature-ed25519`` / ``telnyx-timestamp`` with
    :meth:`TelnyxSMSProvider.verify_signature` before calling this — it also
    rejects replays outside a five-minute window, which the parser cannot.
    """
    if strict and not _is_telnyx_inbound(payload):
        event_type = payload.get("data", {}).get("event_type", "unknown")
        direction = payload.get("data", {}).get("payload", {}).get("direction", "unknown")
        raise ValueError(
            f"Not an inbound message (event_type={event_type}, direction={direction}). "
            f"Use extract_sms_meta() with meta.is_inbound to filter webhooks."
        )

    data = payload["data"]["payload"]
    body = data.get("text", "")

    media: list[dict[str, str | None]] = []
    for m in data.get("media", []):
        if url := m.get("url"):
            media.append(
                {
                    "url": url,
                    "mime_type": m.get("content_type"),
                }
            )

    return InboundMessage(
        channel_id=channel_id,
        sender_id=data["from"]["phone_number"],
        content=build_inbound_content(body, media),
        external_id=data["id"],
        provider_message_id=data["id"],
        idempotency_key=data["id"],
        metadata={
            "destination_number": data["to"][0]["phone_number"],
            "received_at": data.get("received_at"),
        },
        # RFC §5.2 — the provider's payload verbatim. The parser lifts the
        # fields RoomKit models; everything else survives only here.
        raw_payload=dict(payload),
    )
