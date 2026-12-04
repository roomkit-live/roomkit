"""Telnyx RCS provider — sends RCS messages via the Telnyx REST API."""

from __future__ import annotations

import time
from typing import Any

import httpx2
from pydantic import BaseModel, SecretStr, field_validator

from roomkit.core._max_length import _cut
from roomkit.models.delivery import InboundMessage
from roomkit.models.event import RoomEvent
from roomkit.providers._url_refusal import masking_url_refusal
from roomkit.providers.http_errors import final_refusal, refused_with_status
from roomkit.providers.rcs.base import RCSDeliveryResult, RCSProvider
from roomkit.providers.sms.meta import (
    build_inbound_content,
    extract_media_urls,
    extract_text_body,
)
from roomkit.providers.url_safety import validate_api_base_url
from roomkit.providers.utils import KEEP_SECRETS_OUT_OF_ERRORS, exception_text, http_timeout

_TEXT_LIMIT = 3072
"""The most characters Telnyx takes of an RCS message's text."""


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


class TelnyxRCSProvider(RCSProvider):
    """RCS provider using the Telnyx REST API.

    Telnyx RCS uses the same /v2/messages endpoint as SMS, with the RCS
    agent_id as the sender. That endpoint takes no setting that holds a
    message to RCS, so ``send(fallback=False)`` is not applied; the
    result's ``channel_used`` and ``fallback`` tell which channel carried
    the message.

    Example:
        config = TelnyxRCSConfig(
            api_key="KEY...",
            agent_id="your-rcs-agent-id",
        )
        provider = TelnyxRCSProvider(config)
        result = await provider.send(event, to="+14155551234")
    """

    def __init__(self, config: TelnyxRCSConfig, public_key: str | None = None) -> None:
        """Initialize the Telnyx RCS provider.

        Args:
            config: Telnyx RCS configuration.
            public_key: Telnyx public key for webhook signature verification.
                Found in Mission Control Portal > Keys & Credentials > Public Key.
        """
        self._config = config
        self._public_key = public_key
        self._client: httpx2.AsyncClient = masking_url_refusal(
            lambda: httpx2.AsyncClient(timeout=http_timeout(config))
        )

    @property
    def sender_id(self) -> str:
        """RCS agent ID used as sender."""
        return self._config.agent_id

    async def send(
        self,
        event: RoomEvent,
        to: str,
        *,
        fallback: bool = True,
    ) -> RCSDeliveryResult:
        """Send an RCS message via Telnyx.

        Args:
            event: The room event containing the message content.
            to: Recipient phone number (E.164 format).
            fallback: Not applied: /v2/messages takes no setting that holds
                a message to RCS, so ``False`` sends the same request as
                ``True``.

        Returns:
            Result with delivery info including channel used. The text is
            cut by RFC §6.6's rule (the ``...`` marker) to the 3072
            characters Telnyx takes of it.
        """
        content = event.content
        body = _cut(extract_text_body(content), _TEXT_LIMIT)
        media_urls = extract_media_urls(content)

        if not body and not media_urls:
            return final_refusal("empty_message", result_cls=RCSDeliveryResult)

        headers = {
            "Authorization": f"Bearer {self._config.api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }

        payload: dict[str, Any] = {
            "from": self._config.agent_id,
            "to": to,
            "type": "RCS",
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
                attributes={"provider": "TelnyxRCSProvider"},
            )
        except httpx2.TimeoutException:
            return RCSDeliveryResult(success=False, error="timeout")
        except httpx2.HTTPStatusError as exc:
            status = exc.response.status_code
            if status == 401:
                return refused_with_status(status, "auth_error", result_cls=RCSDeliveryResult)
            if status == 429:
                return refused_with_status(status, "rate_limit", result_cls=RCSDeliveryResult)
            if status == 400:
                try:
                    error_data = exc.response.json()
                    errors = error_data.get("errors", [])
                    if errors:
                        error_code = errors[0].get("code", "invalid_request")
                        error_msg = errors[0].get("detail", "")
                    else:
                        error_code = "invalid_request"
                        error_msg = ""
                    return refused_with_status(
                        status,
                        f"telnyx_{error_code}",
                        {"message": error_msg},
                        result_cls=RCSDeliveryResult,
                    )
                except Exception:
                    return refused_with_status(
                        status, "invalid_request", result_cls=RCSDeliveryResult
                    )
            return refused_with_status(status, f"http_{status}", result_cls=RCSDeliveryResult)
        except httpx2.HTTPError as exc:
            return RCSDeliveryResult(success=False, error=exception_text(exc))

        return self._parse_response(data)

    @staticmethod
    def _parse_response(data: dict[str, Any]) -> RCSDeliveryResult:
        """Parse Telnyx API response into RCSDeliveryResult."""
        message_data = data.get("data", {})
        message_id = message_data.get("id")
        message_type = message_data.get("type", "RCS")

        # Determine if fallback occurred based on message type
        channel_used = "rcs" if message_type == "RCS" else "sms"
        fallback_occurred = channel_used == "sms"

        return RCSDeliveryResult(
            success=True,
            provider_message_id=message_id,
            channel_used=channel_used,
            fallback=fallback_occurred,
        )

    async def check_capability(self, phone_number: str) -> bool:
        """Check if a phone number supports RCS.

        Args:
            phone_number: Phone number to check (E.164 format).

        Returns:
            True if the number supports RCS, False otherwise.
        """
        headers = {
            "Authorization": f"Bearer {self._config.api_key.get_secret_value()}",
        }

        url = (
            f"{self._config.api_base_url}/v2/messaging/rcs/capabilities/"
            f"{self._config.agent_id}/{phone_number}"
        )

        try:
            resp = await self._client.get(url, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        except httpx2.HTTPError:
            return False

        # Check if RCS is supported
        capabilities = data.get("data", {})
        return bool(capabilities.get("rcs_enabled", False))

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
                "public_key must be provided to TelnyxRCSProvider for signature verification"
            )
        from roomkit.providers.telnyx._signature import verify_telnyx_signature

        return verify_telnyx_signature(
            payload=payload,
            signature=signature,
            timestamp=timestamp,
            public_key=self._public_key,
            tolerance_seconds=tolerance_seconds,
        )

    async def close(self) -> None:
        """Close the HTTP client."""
        await self._client.aclose()


def _is_telnyx_rcs_inbound(payload: dict[str, Any]) -> bool:
    """Check if a Telnyx RCS webhook is an inbound message (internal use)."""
    event_data = payload.get("data", {})
    event_type = str(event_data.get("event_type", ""))
    direction = str(event_data.get("payload", {}).get("direction", ""))

    return event_type == "message.received" and direction == "inbound"


def parse_telnyx_rcs_webhook(
    payload: dict[str, Any],
    channel_id: str,
    *,
    strict: bool = True,
) -> InboundMessage:
    """Convert a Telnyx RCS webhook POST body into an InboundMessage.

    Telnyx RCS webhooks use JSON format (unlike SMS which can be form-encoded).
    The webhook structure follows the same pattern as SMS but includes RCS-specific
    fields like agent_id.

    Args:
        payload: The webhook POST body as a dictionary.
        channel_id: The channel ID to associate with the message.
        strict: If True (default), raises ValueError for non-inbound webhooks.
            Set to False to skip validation (not recommended).

    Returns:
        An InboundMessage ready for process_inbound().

    Raises:
        ValueError: If strict=True and the webhook is not an inbound message.
    """
    if strict and not _is_telnyx_rcs_inbound(payload):
        event_type = payload.get("data", {}).get("event_type", "unknown")
        direction = payload.get("data", {}).get("payload", {}).get("direction", "unknown")
        raise ValueError(
            f"Not an inbound message (event_type={event_type}, direction={direction}). "
            f"Use extract_sms_meta() with meta.is_inbound to filter webhooks."
        )
    data = payload.get("data", {}).get("payload", {})

    # Extract text content
    body = data.get("text", "")

    # Extract media (RCS supports rich media)
    media: list[dict[str, str | None]] = []
    for m in data.get("media", []):
        if url := m.get("url"):
            media.append(
                {
                    "url": url,
                    "mime_type": m.get("content_type"),
                }
            )

    # RCS can also have user_file for file transfers
    user_file = data.get("user_file", {}).get("payload", {})
    if user_file and (file_uri := user_file.get("file_uri")):
        media.append(
            {
                "url": file_uri,
                "mime_type": user_file.get("mime_type"),
            }
        )

    # Get sender info
    from_data = data.get("from", {})
    sender = from_data.get("phone_number", "")

    # Get recipient info (the RCS agent)
    to_data = data.get("to", {})
    agent_id = to_data.get("agent_id", "")

    return InboundMessage(
        channel_id=channel_id,
        sender_id=sender,
        content=build_inbound_content(body, media),
        external_id=data.get("id"),
        provider_message_id=data.get("id"),
        idempotency_key=data.get("id"),
        metadata={
            "agent_id": agent_id,
            "agent_name": to_data.get("agent_name", ""),
            "received_at": data.get("received_at"),
            "type": data.get("type", "RCS"),
            # RCS-specific: suggestion responses
            "suggestion_response": data.get("suggestion_response"),
            # RCS-specific: location sharing
            "location": data.get("location"),
        },
        # RFC §5.2 — the provider's payload verbatim. The parser lifts the
        # fields RoomKit models; everything else survives only here.
        raw_payload=dict(payload),
    )
