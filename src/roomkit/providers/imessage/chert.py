"""Chert Dedicated text messages and authenticated inbound events."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import time
from collections.abc import AsyncGenerator
from typing import Any
from urllib.parse import quote

import httpx2
from pydantic import BaseModel, Field, SecretStr, field_validator

from roomkit.models.delivery import InboundMessage, ProviderResult
from roomkit.models.event import RoomEvent, TextContent
from roomkit.providers._url_refusal import masking_url_refusal
from roomkit.providers.http_errors import final_refusal
from roomkit.providers.imessage.base import IMessageProvider
from roomkit.providers.utils import KEEP_SECRETS_OUT_OF_ERRORS, http_timeout

_API = "https://console.chert.dev/api/v1"
_SIGNATURE = re.compile(r"t=([0-9]{1,12}),v1=([0-9a-fA-F]{64})")


class ChertConfig(BaseModel):
    """Dedicated tenant credentials. The subscription secret only verifies webhooks."""

    model_config = KEEP_SECRETS_OUT_OF_ERRORS
    tenant: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    signing_secret: SecretStr
    webhook_secret: SecretStr | None = None
    timeout: float = Field(default=30, gt=0)
    connect_timeout: float = Field(default=5, gt=0)

    @field_validator("signing_secret", "webhook_secret")
    @classmethod
    def _dedicated(cls, secret: SecretStr | None) -> SecretStr | None:
        if secret is not None:
            value = secret.get_secret_value()
            if value.startswith(("ftk_", "ftu_")) or not re.fullmatch(r"[!-~]+", value):
                raise ValueError("Expected a Dedicated tenant or subscription secret")
        return secret


def _string(value: Any) -> str:
    return value if isinstance(value, str) and value.strip() else ""


def _object(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _segment(value: str) -> str:
    if value in (".", "..") or not value.strip() or "/" in value or "\\" in value:
        raise ValueError("Invalid Chert identifier")
    return quote(value, safe="")


def _key(event: RoomEvent, to: str) -> str:
    # An event can be broadcast to multiple destinations in the same tenant.
    scope = json.dumps([event.room_id, event.id, to], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(scope.encode()).hexdigest()


def _failure(error: str) -> ProviderResult:
    return final_refusal(error, result_cls=ProviderResult)


def _receipt(value: dict[str, Any]) -> ProviderResult:
    message = _object(value.get("message")) or value
    message_id = _string(message.get("message_id")) or _string(message.get("id"))
    status = _string(message.get("status")) or _string(message.get("state"))
    if not message_id or not status:
        return _failure("invalid_response")
    accepted = status in {
        "queued",
        "pending",
        "dispatching",
        "sent",
        "delivered",
        "read",
        "duplicate",
    }
    metadata: dict[str, Any] = {"status": status, "retryable": False}
    for field in ("chat_id", "service"):
        if item := _string(message.get(field)):
            metadata[field] = item
    return ProviderResult(
        success=accepted,
        provider_message_id=message_id,
        error=None if accepted else "send_unconfirmed",
        metadata=metadata,
    )


async def _post(
    client: httpx2.AsyncClient, url: str, body: dict[str, Any], headers: dict[str, str]
) -> ProviderResult:
    # A timed-out or undecodable send could already have reached a phone.
    try:
        response = await client.post(url, json=body, headers=headers)
    except httpx2.HTTPError:
        return _failure("send_unconfirmed")
    if not response.is_success:
        return _failure(f"http_{response.status_code}")
    try:
        value = _object(response.json())
    except ValueError:
        return _failure("invalid_response")
    return _receipt(_object(value.get("data")) or value)


class ChertIMessageProvider(IMessageProvider):
    """Dedicated one-to-one iMessage. Replies address the chat, never the author."""

    def __init__(self, config: ChertConfig) -> None:
        self._config = config
        self._client = masking_url_refusal(
            lambda: httpx2.AsyncClient(timeout=http_timeout(config))
        )

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": "Bearer " + self._config.signing_secret.get_secret_value(),
            "x-chert-tenant": self._config.tenant,
        }

    async def send(self, event: RoomEvent, to: str) -> ProviderResult:
        """Reply to a Chert chat with the same send key for each replay."""
        if not isinstance(event.content, TextContent) or not event.content.body.strip():
            return _failure("text_required")
        try:
            path = _segment(to)
        except ValueError:
            return _failure("invalid_chat")
        body = {
            "message": {
                "parts": [{"type": "text", "value": event.content.body}],
                "idempotency_key": _key(event, to),
            }
        }
        return await _post(self._client, f"{_API}/chats/{path}/messages", body, self._headers())

    async def send_to_handle(
        self, event: RoomEvent, handle: str, *, phone_line_id: str | None = None
    ) -> ProviderResult:
        """Initiate a chat explicitly. Use the returned chat_id for replies."""
        if not isinstance(event.content, TextContent) or not event.content.body.strip():
            return _failure("text_required")
        if not re.fullmatch(r"\+[1-9][0-9]{6,14}|[^@\s]+@[^@\s]+", handle):
            return _failure("invalid_handle")
        body = {
            "phone": handle,
            "body": event.content.body,
            "idempotency_key": _key(event, handle),
        }
        if phone_line_id:
            body["phone_line_id"] = phone_line_id
        return await _post(self._client, f"{_API}/send", body, self._headers())

    async def message_status(self, message_id: str) -> ProviderResult:
        """Check a pending send without submitting it again."""
        response = await self._client.get(
            f"{_API}/messages/{_segment(message_id)}", headers=self._headers()
        )
        response.raise_for_status()
        return _receipt(_object(response.json()))

    def verify_signature(self, payload: bytes, signature: str) -> bool:
        """Check X-Webhook-Signature over the raw bytes before decoding JSON."""
        secret = self._config.webhook_secret
        match = _SIGNATURE.fullmatch(signature)
        if not secret or not match:
            return False
        stamp, mac = match.groups()
        if abs(time.time() - int(stamp)) > 300:
            return False
        expected = hmac.digest(
            secret.get_secret_value().encode(), stamp.encode() + b"." + payload, "sha256"
        )
        return hmac.compare_digest(expected, bytes.fromhex(mac))

    def webhook(self, payload: bytes, signature: str, *, channel_id: str) -> InboundMessage | None:
        """Reject unsigned requests and ignore receipts, groups, echoes and non-text events."""
        if not self.verify_signature(payload, signature):
            raise ValueError("Invalid Chert webhook signature")
        return self._inbound(_object(json.loads(payload)), channel_id)

    def _inbound(self, event: dict[str, Any], channel_id: str) -> InboundMessage | None:
        if (
            event.get("partner_id") != self._config.tenant
            or event.get("event_type") != "message.received"
        ):
            return None
        data = _object(event.get("data"))
        chat = _object(data.get("chat"))
        message = _object(data.get("message"))
        sender = _object(message.get("sender_handle"))
        parts = message.get("parts")
        if (
            chat.get("is_group") is not False
            or message.get("direction") != "inbound"
            or sender.get("is_me") is not False
            or not isinstance(parts, list)
        ):
            return None
        text = "\n".join(
            _string(part.get("value"))
            for part in parts
            if isinstance(part, dict) and part.get("type") == "text" and _string(part.get("value"))
        )
        chat_id = _string(chat.get("id"))
        author = _string(sender.get("handle"))
        message_id = _string(message.get("id"))
        key = _string(event.get("event_id"))
        if not all((chat_id, author, message_id, key, text)):
            return None
        return InboundMessage(
            channel_id=channel_id,
            sender_id=author,
            content=TextContent(body=text),
            external_id=message_id,
            provider_message_id=message_id,
            idempotency_key=key,
            metadata={"chat_id": chat_id},
            raw_payload=event,
        )

    async def events(
        self, *, channel_id: str, since: str | None = None
    ) -> AsyncGenerator[InboundMessage]:
        """Read authenticated SSE. Resume on the server's TTL close, surface other failures."""
        headers = {**self._headers(), "Accept": "text/event-stream"}
        while True:
            params = {"since": since} if since else {}
            async with self._client.stream(
                "GET", f"{_API}/events/stream", headers=headers, params=params
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    frame = _object(json.loads(line[5:]))
                    if frame.get("reason") == "ttl_reached":
                        cursor = _string(frame.get("reconnect_with_since"))
                        if not cursor or since == cursor:
                            raise ValueError("Missing or stale Chert stream cursor")
                        since = cursor
                        break
                    if inbound := self._inbound(_object(frame.get("payload")), channel_id):
                        yield inbound
                else:
                    raise ConnectionError("Unexpected end of Chert event stream")

    async def close(self) -> None:
        await self._client.aclose()
