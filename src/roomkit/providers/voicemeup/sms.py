"""VoiceMeUp SMS provider — sends SMS via the VoiceMeUp REST API."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx2

from roomkit.core.task_utils import log_task_exception
from roomkit.models.delivery import InboundMessage, ProviderResult
from roomkit.models.event import RoomEvent
from roomkit.providers._url_refusal import masking_url_refusal
from roomkit.providers.http_errors import (
    final_refusal,
    fully_sent,
    handle_http_error,
    partly_sent,
)
from roomkit.providers.sms.base import SMSProvider
from roomkit.providers.sms.meta import (
    build_inbound_content,
    extract_media_urls,
    extract_text_body,
)
from roomkit.providers.utils import http_timeout
from roomkit.providers.voicemeup.config import VoiceMeUpConfig
from roomkit.telemetry.redaction import redact

logger = logging.getLogger(__name__)

# The most characters (code points) sent in one queue_sms message.
_MAX_SEGMENT_LENGTH = 1000
# What a part may end with where no line break is cut at: ASCII whitespace,
# as textwrap read it, the line break aside, which is looked for first.
_WORD_BREAKS = " \t\r\x0b\x0c"


# ---------------------------------------------------------------------------
# MMS Aggregation helpers (stateless — state lives on the provider instance)
# ---------------------------------------------------------------------------


@dataclass
class _PendingMMS:
    """Buffered first part of a split MMS webhook."""

    payload: dict[str, Any]
    text: str
    timestamp: float
    channel_id: str


def _is_mms_metadata_wrapper(url: str | None, mime_type: str | None) -> bool:
    """Check if attachment is a VoiceMeUp MMS metadata wrapper (not real media)."""
    if not url:
        return False
    if url.endswith(".mms.html"):
        return True
    return mime_type == "text/html" and ".mms." in url


def _make_correlation_key(payload: dict[str, Any]) -> str:
    """Create a key to correlate split MMS webhooks."""
    return (
        f"{payload.get('source_number', '')}:"
        f"{payload.get('destination_number', '')}:"
        f"{payload.get('datetime_transmission', '')}"
    )


def _build_inbound_message(payload: dict[str, Any], channel_id: str) -> InboundMessage:
    """Build an InboundMessage from a VoiceMeUp webhook payload."""
    body = payload.get("message", "")

    media: list[dict[str, str | None]] = []
    attachment_url = payload.get("attachment") or payload.get("attachment_url")
    if attachment_url:
        media.append(
            {
                "url": attachment_url,
                "mime_type": payload.get("attachment_mime_type") or payload.get("attachment_type"),
            }
        )

    return InboundMessage(
        channel_id=channel_id,
        sender_id=payload.get("source_number", ""),
        content=build_inbound_content(body, media),
        external_id=payload.get("sms_hash"),
        provider_message_id=payload.get("sms_hash"),
        idempotency_key=payload.get("sms_hash"),
        metadata={
            "destination_number": payload.get("destination_number", ""),
            "direction": payload.get("direction", "inbound"),
            "datetime_transmission": payload.get("datetime_transmission", ""),
            "has_attachment": bool(media),
        },
        # RFC §5.2 — the provider's payload verbatim. The parser lifts the
        # fields RoomKit models; everything else survives only here.
        raw_payload=dict(payload),
    )


def _cut_in(window: str) -> int:
    """How many characters of *window*, the most a part takes, the part
    keeps: up to its last line break, else up to its last whitespace, where
    that is at least half of them; else all, so that no part is kept short
    and costs one more message. The break or the whitespace ends the part."""
    half = len(window) // 2
    line = window.rfind("\n") + 1
    if line >= half:
        return line
    word = max(window.rfind(space) for space in _WORD_BREAKS) + 1
    return word if word >= half else len(window)


def _strip_plus(number: str) -> str:
    """Strip leading '+' from an E.164 phone number."""
    return number.lstrip("+")


# ---------------------------------------------------------------------------
# SMS Provider
# ---------------------------------------------------------------------------


class VoiceMeUpSMSProvider(SMSProvider):
    """SMS provider using the VoiceMeUp REST API.

    MMS aggregation state is per-instance, supporting multi-tenant
    deployments where each tenant has its own provider.
    """

    def __init__(self, config: VoiceMeUpConfig) -> None:
        self._config = config
        self._client: httpx2.AsyncClient = masking_url_refusal(
            lambda: httpx2.AsyncClient(timeout=http_timeout(config))
        )
        # Per-instance MMS aggregation state
        self._mms_buffer: dict[str, _PendingMMS] = {}
        self._mms_timeout_seconds: float = 5.0
        self._mms_on_timeout: Callable[[InboundMessage], Awaitable[None] | None] | None = None

    @property
    def from_number(self) -> str:
        return self._config.from_number

    def configure_mms(
        self,
        *,
        timeout_seconds: float = 5.0,
        on_timeout: Callable[[InboundMessage], Awaitable[None] | None] | None = None,
    ) -> None:
        """Configure MMS aggregation for this provider instance.

        Args:
            timeout_seconds: How long to wait for the second MMS part.
            on_timeout: Callback invoked with text-only message if image
                never arrives. If not set, orphaned messages are logged.
        """
        self._mms_timeout_seconds = timeout_seconds
        self._mms_on_timeout = on_timeout

    def parse_inbound(
        self,
        payload: dict[str, Any],
        channel_id: str,
    ) -> InboundMessage | None:
        """Parse a VoiceMeUp webhook using this instance's MMS buffer.

        Handles split MMS aggregation: buffers the first part (text +
        metadata wrapper) and merges it with the second (actual media).

        Returns:
            InboundMessage if ready to process, None if buffered.
        """
        attachment_url = payload.get("attachment") or payload.get("attachment_url")
        attachment_mime = payload.get("attachment_mime_type") or payload.get("attachment_type")

        # First part of split MMS — buffer it
        if _is_mms_metadata_wrapper(attachment_url, attachment_mime):
            key = _make_correlation_key(payload)
            self._mms_buffer[key] = _PendingMMS(
                payload=payload,
                text=payload.get("message", ""),
                timestamp=time.time(),
                channel_id=channel_id,
            )
            with contextlib.suppress(RuntimeError):
                task = asyncio.get_running_loop().create_task(self._handle_mms_timeout(key))
                task.add_done_callback(log_task_exception)
            logger.debug("VoiceMeUp MMS: buffered first part for %s", redact(key))
            return None

        # Second part — merge with buffered first part
        key = _make_correlation_key(payload)
        if key in self._mms_buffer:
            pending = self._mms_buffer.pop(key)
            merged_payload = dict(payload)
            merged_payload["message"] = pending.text
            first_hash = pending.payload.get("sms_hash", "")
            second_hash = payload.get("sms_hash", "")
            merged_payload["sms_hash"] = f"{first_hash}+{second_hash}"
            logger.debug("VoiceMeUp MMS: merged text + media for %s", redact(key))
            return _build_inbound_message(merged_payload, channel_id)

        # Regular SMS or standalone MMS
        return _build_inbound_message(payload, channel_id)

    async def _handle_mms_timeout(self, key: str) -> None:
        """Emit buffered message as text-only if timeout expires."""
        await asyncio.sleep(self._mms_timeout_seconds)

        if key not in self._mms_buffer:
            return

        pending = self._mms_buffer.pop(key)
        payload_copy = dict(pending.payload)
        for k in ("attachment", "attachment_url", "attachment_mime_type", "attachment_type"):
            payload_copy.pop(k, None)

        message = _build_inbound_message(payload_copy, pending.channel_id)

        if self._mms_on_timeout:
            logger.debug("VoiceMeUp MMS timeout: invoking callback for %s", redact(key))
            result = self._mms_on_timeout(message)
            if asyncio.iscoroutine(result):
                await result
        else:
            logger.warning(
                "VoiceMeUp MMS timeout: discarding orphaned text "
                "(set on_timeout via configure_mms to handle this)"
            )
            logger.debug(
                "VoiceMeUp MMS timeout: the orphaned text came from %s",
                redact(pending.payload.get("source_number")),
            )

    async def send(self, event: RoomEvent, to: str, from_: str | None = None) -> ProviderResult:
        body = extract_text_body(event.content)
        media_urls = extract_media_urls(event.content)

        if not body and not media_urls:
            return final_refusal("empty_message", result_cls=ProviderResult)

        from_number = _strip_plus(from_ or self._config.from_number)
        to_number = _strip_plus(to)

        # An MMS is one message, its text with its first attachment; a text
        # alone goes out in segments.
        messages: list[tuple[str, str | None]] = (
            [(body or "", media_urls[0])]
            if media_urls
            else [(segment, None) for segment in self._split_message(body)]
        )
        sent: list[ProviderResult] = []
        for message, attachment in messages:
            result = await self._send_message(
                message, to_number, from_number, attachment=attachment
            )
            if not result.success:
                return partly_sent(result, sent)
            sent.append(result)
        return fully_sent(sent)

    async def _send_message(
        self, message: str, to: str, from_: str, *, attachment: str | None = None
    ) -> ProviderResult:
        url = f"{self._config.base_url}queue_sms"

        form_data: dict[str, str] = {
            "username": self._config.username,
            "auth_token": self._config.auth_token.get_secret_value(),
            "source_number": from_,
            "destination_number": to,
        }

        if message:
            form_data["message"] = message

        if attachment:
            form_data["attachment"] = attachment

        try:
            t0 = time.monotonic()
            resp = await self._client.post(url, data=form_data)
            resp.raise_for_status()
            send_ms = (time.monotonic() - t0) * 1000
            data = resp.json()

            from roomkit.telemetry.noop import NoopTelemetryProvider

            _tel = getattr(self, "_telemetry", None) or NoopTelemetryProvider()
            _tel.record_metric(
                "roomkit.delivery.send_ms",
                send_ms,
                unit="ms",
                attributes={"provider": "VoiceMeUpSMSProvider"},
            )
        except (
            httpx2.TimeoutException,
            httpx2.HTTPStatusError,
            httpx2.HTTPError,
        ) as exc:
            return handle_http_error(exc, httpx2)

        return self._parse_response(data)

    @staticmethod
    def _parse_response(data: dict[str, Any]) -> ProviderResult:
        details = data.get("response_details", {})
        status = details.get("response_status", "")

        if status == "error":
            messages = details.get("response_messages", {}).get("message", [])
            if isinstance(messages, dict):
                messages = [messages]
            code = messages[0].get("code", "unknown_error") if messages else "unknown_error"
            description = messages[0].get("_content", code) if messages else code
            return ProviderResult(success=False, error=code, metadata={"description": description})

        messages = details.get("response_messages", {}).get("message", [])
        if isinstance(messages, dict):
            messages = [messages]

        sms_id: str | None = None
        for msg in messages:
            if msg.get("code") == "queued_sms_hash":
                sms_id = msg.get("_content")
                break

        return ProviderResult(success=True, provider_message_id=sms_id)

    @staticmethod
    def _split_message(text: str) -> list[str]:
        """*text* in parts of at most ``_MAX_SEGMENT_LENGTH`` characters
        that join back to it, byte for byte, each cut by :func:`_cut_in`."""
        parts: list[str] = []
        start = 0
        while len(text) - start > _MAX_SEGMENT_LENGTH:
            window = text[start : start + _MAX_SEGMENT_LENGTH]
            cut = _cut_in(window)
            parts.append(window[:cut])
            start += cut
        parts.append(text[start:])
        return parts

    async def close(self) -> None:
        await self._client.aclose()
