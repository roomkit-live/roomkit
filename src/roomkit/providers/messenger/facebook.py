"""Facebook Messenger provider — sends messages via the Messenger Platform Send API.

A Send API message carries a text or an attachment, never both. An event is
sent as one message or several, in order: a text; a ``MediaContent`` as an
attachment of the type its MIME type names, its caption the text after it;
a ``CompositeContent`` part by part. A media linked by URL is fetched by
Meta; a ``data:`` URI's bytes are uploaded with the message (``filedata``).
A media Meta cannot be sent, a reference (RFC §6.4) among them, fails the
whole event with ``invalid_media`` before any message is sent. A message
refused once another went out fails the event, final, with the ids sent.

A refusal is retryable when Meta documents its Graph error code as a
temporary failure or a rate limit, which it sends under a 400 as well, or
when its HTTP status is transient (RFC §6.7); any other is final. So is an
answer of success the provider cannot read, as Meta may have sent the message.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx2

from roomkit._media import is_link
from roomkit.models.delivery import ProviderResult
from roomkit.models.event import CompositeContent, EventContent, MediaContent, RoomEvent
from roomkit.providers._url_refusal import masking_url_refusal
from roomkit.providers.http_errors import (
    RETRYABLE_STATUS_CODES,
    final_refusal,
    partly_sent,
    refused_with_status,
)
from roomkit.providers.messenger.base import MessengerProvider
from roomkit.providers.messenger.config import MessengerConfig
from roomkit.providers.utils import http_timeout, parse_data_uri
from roomkit.telemetry.noop import NoopTelemetryProvider

# The attachment types a MIME type's top-level type names; any other is a file.
_ATTACHMENT_TYPES = frozenset({"image", "video", "audio"})

# What a form part's header cannot hold, as httpx2 refuses it: a control
# character but a tab.
_HEADER_CONTROL = re.compile(r"[\x00-\x08\x0a-\x1f\x7f]")

# The Graph error codes Meta says to wait and retry on: a temporary failure
# (1, 2, 341, 368; Graph API error handling guide) and a rate limit reached
# (4, 17, 32, 613, and the Business Use Case limits of a Page token's calls,
# 80001, and of Messenger's, 80006; Graph API rate limiting guide; and 9, a
# user performing too many actions, subcode 2018352; Messenger Platform
# error codes).
_TRANSIENT_GRAPH_CODES = frozenset({1, 2, 4, 9, 17, 32, 341, 368, 613, 80001, 80006})


@dataclass(frozen=True)
class _Message:
    """One Send API message: its ``message`` object, and for an upload the
    file sent as ``filedata`` (its name, bytes and MIME type)."""

    message: dict[str, Any]
    upload: tuple[str, bytes, str] | None = None


class FacebookMessengerProvider(MessengerProvider):
    """Send messages via the Facebook Messenger Platform Send API."""

    def __init__(self, config: MessengerConfig) -> None:
        self._config = config
        self._client: httpx2.AsyncClient = masking_url_refusal(
            lambda: httpx2.AsyncClient(timeout=http_timeout(config))
        )

    async def send(self, event: RoomEvent, to: str) -> ProviderResult:
        try:
            messages = _messages_of(event.content)
        except ValueError:
            return final_refusal("invalid_media", result_cls=ProviderResult)
        if not messages:
            return final_refusal("empty_message", result_cls=ProviderResult)
        anchor: str | None = None
        sent: list[ProviderResult] = []
        for message in messages:
            result = await self._send_message(message, to)
            if not result.success:
                # A retry would send the messages before it again.
                return partly_sent(result, sent)
            sent.append(result)
            anchor = anchor or result.provider_message_id
        return ProviderResult(success=True, provider_message_id=anchor)

    async def _send_message(self, message: _Message, to: str) -> ProviderResult:
        """Send one message to *to*."""
        try:
            t0 = time.monotonic()
            resp = await self._client.post(
                self._config.base_url,
                headers={
                    "Authorization": f"Bearer {self._config.page_access_token.get_secret_value()}",
                },
                **_request_of(message, to),
            )
            resp.raise_for_status()
            send_ms = (time.monotonic() - t0) * 1000
            data = resp.json()

            _tel = getattr(self, "_telemetry", None) or NoopTelemetryProvider()
            _tel.record_metric(
                "roomkit.delivery.send_ms",
                send_ms,
                unit="ms",
                attributes={"provider": "FacebookMessengerProvider"},
            )
        except httpx2.TimeoutException:
            return ProviderResult(success=False, error="timeout")
        except httpx2.HTTPStatusError as exc:
            return self._parse_error(exc)
        except httpx2.HTTPError as exc:
            return ProviderResult(success=False, error=str(exc))
        except ValueError:
            # A 2xx carrying something other than JSON: an intercepting
            # proxy's page passes raise_for_status intact.
            return _unreadable()
        return _result_of(data)

    @staticmethod
    def _parse_error(exc: Any) -> ProviderResult:
        """Extract a Facebook Graph API error message when available,
        declared retryable by its code or the answer's HTTP status."""
        status = exc.response.status_code
        try:
            body = exc.response.json()
            error = body.get("error", {})
            code = error.get("code", status)
            message = error.get("message", "")
        except Exception:
            return refused_with_status(status, f"http_{status}", result_cls=ProviderResult)
        retryable = status in RETRYABLE_STATUS_CODES or _transient(code)
        return ProviderResult(
            success=False,
            error=f"graph_{code}",
            metadata={"message": message, "retryable": retryable},
        )

    def verify_signature(
        self,
        payload: bytes,
        signature: str,
    ) -> bool:
        """Verify a Facebook Messenger webhook signature using HMAC-SHA256.

        Facebook sends an ``X-Hub-Signature-256`` header with format
        ``sha256=<hex_digest>``.  This method computes the expected
        HMAC-SHA256 of *payload* using the ``app_secret`` from config
        and performs a constant-time comparison.

        Args:
            payload: Raw request body bytes.
            signature: Value of the ``X-Hub-Signature-256`` header.

        Returns:
            True if the signature is valid, False otherwise.

        Raises:
            ValueError: If ``app_secret`` was not provided in config.
        """
        if not self._config.app_secret:
            raise ValueError(
                "app_secret must be provided in MessengerConfig for signature verification"
            )

        prefix = "sha256="
        if not signature.startswith(prefix):
            return False

        expected = hmac.new(
            self._config.app_secret.get_secret_value().encode(),
            payload,
            hashlib.sha256,
        ).hexdigest()

        return hmac.compare_digest(expected, signature[len(prefix) :])

    async def close(self) -> None:
        await self._client.aclose()


def _unreadable() -> ProviderResult:
    """A 2xx whose body the provider cannot read: final, as Telegram's and an
    AI provider's unreadable answer are (RFC §6.7), since Meta may have sent
    the message."""
    return final_refusal("invalid_response", result_cls=ProviderResult)


def _result_of(answer: Any) -> ProviderResult:
    """The result a Send API answer of success says: the message it took,
    under its ``message_id`` (none when it names none); unreadable when the
    answer is no JSON object or its ``message_id`` no text."""
    if not isinstance(answer, dict):
        return _unreadable()
    message_id = answer.get("message_id")
    if message_id is not None and not isinstance(message_id, str):
        return _unreadable()
    return ProviderResult(success=True, provider_message_id=message_id)


def _transient(code: Any) -> bool:
    """Whether *code*, a Graph error's, is one Meta says to wait and retry on."""
    return isinstance(code, int) and not isinstance(code, bool) and code in _TRANSIENT_GRAPH_CODES


def _request_of(message: _Message, to: str) -> dict[str, Any]:
    """The body of the request sending *message* to *to*: JSON, or a form
    with its upload."""
    if message.upload is None:
        return {
            "json": {
                "recipient": {"id": to},
                "messaging_type": "RESPONSE",
                "message": message.message,
            }
        }
    return {
        "data": {
            "recipient": json.dumps({"id": to}),
            "messaging_type": "RESPONSE",
            "message": json.dumps(message.message),
        },
        "files": {"filedata": message.upload},
    }


def _messages_of(content: EventContent) -> list[_Message]:
    """The messages *content* is sent as, in order; none for a content
    with nothing to send.

    Raises:
        ValueError: A media Meta cannot be sent (:func:`_attachment_of`).
    """
    if isinstance(content, CompositeContent):
        return [message for part in content.parts for message in _messages_of(part)]
    if isinstance(content, MediaContent):
        messages = [_attachment_of(content)]
        if content.caption:
            messages.append(_Message({"text": content.caption}))
        return messages
    # The body a text, a rich text, a system message or a template carries,
    # as extract_event_text reads an event's: any other content has none.
    body = getattr(content, "body", None)
    return [_Message({"text": body})] if isinstance(body, str) and body else []


def _attachment_of(media: MediaContent) -> _Message:
    """*media* as an attachment: linked by its URL, or its ``data:`` URI's
    bytes uploaded, under the name it has or ``attachment.<subtype>``.

    Raises:
        ValueError: *media* is a reference (RFC §6.4), which Meta cannot
            fetch; its ``data:`` URI does not decode; or the media type it
            is uploaded as holds a control character.
    """
    top = media.mime_type.split("/", 1)[0].strip().lower()
    kind = top if top in _ATTACHMENT_TYPES else "file"
    if is_link(media.url):
        return _Message({"attachment": {"type": kind, "payload": {"url": media.url}}})
    # Any other URL is a data: URI or a reference, which parse_data_uri refuses.
    mime_type, data = parse_data_uri(media.url, fallback_mime=media.mime_type)
    if _HEADER_CONTROL.search(mime_type):
        raise ValueError("a media type holding a control character")
    name = media.filename or f"attachment.{mime_type.partition('/')[2] or 'bin'}"
    return _Message({"attachment": {"type": kind, "payload": {}}}, (name, data, mime_type))
