"""Generic HTTP webhook provider — POSTs events to a configurable URL."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from typing import TYPE_CHECKING, Any

from roomkit.models.delivery import ProviderResult
from roomkit.models.event import RoomEvent
from roomkit.providers.http.base import HTTPProvider
from roomkit.providers.http.config import HTTPProviderConfig
from roomkit.providers.utils import extract_event_text as _extract_event_text
from roomkit.providers.utils import httpx_timeout

if TYPE_CHECKING:
    import httpx


class WebhookHTTPProvider(HTTPProvider):
    """HTTP provider that POSTs JSON payloads to a webhook URL.

    ``transport`` is handed to the provider's ``httpx.AsyncClient`` as it is.
    The config validates ``webhook_url`` once, when it is built, and the client
    resolves the name again at every send; a caller whose outbound policy must
    judge the address actually dialled (pin-on-connect, see
    :mod:`roomkit.providers.url_safety`) puts that policy here, and a test puts
    a ``MockTransport`` here instead of behind the network. ``None`` leaves
    httpx to build its default transport.

    A subclass shapes what is sent by overriding :meth:`build_payload` (the
    JSON body: a Slack or Teams rendering, say) and :meth:`build_headers` (a
    signature scheme of its own), and reads its settings through
    :attr:`config`.
    """

    def __init__(
        self,
        config: HTTPProviderConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        try:
            import httpx as _httpx
        except ImportError as exc:
            raise ImportError(
                "httpx is required for WebhookHTTPProvider. "
                "Install it with: pip install roomkit[httpx]"
            ) from exc
        self._config = config
        self._httpx = _httpx
        self._client: httpx.AsyncClient = _httpx.AsyncClient(
            timeout=httpx_timeout(config),
            transport=transport,
        )

    @property
    def config(self) -> HTTPProviderConfig:
        """The provider's configuration: the URL, the secret, the headers."""
        return self._config

    async def send(self, event: RoomEvent, to: str) -> ProviderResult:
        text = self._extract_text(event)
        if not text:
            return ProviderResult(success=False, error="empty_message")

        payload = self.build_payload(event, to, text)
        body = json.dumps(payload)
        headers = self.build_headers(body)

        try:
            t0 = time.monotonic()
            resp = await self._client.post(
                self._config.webhook_url,
                content=body,
                headers=headers,
            )
            resp.raise_for_status()
            send_ms = (time.monotonic() - t0) * 1000
            try:
                data: Any = resp.json()
            except (ValueError, TypeError):
                data = {"message_id": None, "raw_text": resp.text}

            from roomkit.telemetry.noop import NoopTelemetryProvider

            _tel = getattr(self, "_telemetry", None) or NoopTelemetryProvider()
            _tel.record_metric(
                "roomkit.delivery.send_ms",
                send_ms,
                unit="ms",
                attributes={"provider": "WebhookHTTPProvider"},
            )
        except (
            self._httpx.TimeoutException,
            self._httpx.HTTPStatusError,
            self._httpx.HTTPError,
        ) as exc:
            from roomkit.providers.http_errors import handle_http_error

            return handle_http_error(exc, self._httpx)

        return self._parse_response(data)

    def build_payload(self, event: RoomEvent, to: str, text: str) -> dict[str, Any]:
        """The JSON body sent for *event* to *to*, *text* its extracted text.

        RoomKit's envelope by default: recipient, channel, room, the text as
        content, and the event's metadata. Override it to send another shape.
        """
        return {
            "recipient_id": to,
            "channel_id": event.source.channel_id,
            "room_id": event.room_id,
            "content": {"type": "text", "body": text},
            "metadata": event.metadata or {},
        }

    def build_headers(self, body: str) -> dict[str, str]:
        """The request headers for *body*, the serialized payload.

        ``Content-Type``, the configured headers, and an
        ``X-RoomKit-Signature`` (HMAC-SHA256 of *body*) when a secret is set.
        Override it to sign another way.
        """
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            **self._config.headers,
        }
        if self._config.secret is not None:
            signature = hmac.new(
                self._config.secret.get_secret_value().encode(),
                body.encode(),
                hashlib.sha256,
            ).hexdigest()
            headers["X-RoomKit-Signature"] = signature
        return headers

    @staticmethod
    def _parse_response(data: Any) -> ProviderResult:
        """The result of a message the webhook took (it answered 2xx).

        The answer only names the id, under ``message_id``: a string as it
        is, a number as its text. An answer that is not a JSON object, or an
        id of another type, gives no id; the message is delivered all the same.
        """
        message_id = data.get("message_id") if isinstance(data, dict) else None
        return ProviderResult(success=True, provider_message_id=_id_text(message_id))

    @staticmethod
    def _extract_text(event: RoomEvent) -> str:
        return _extract_event_text(event)

    async def close(self) -> None:
        await self._client.aclose()


def _id_text(value: Any) -> str | None:
    """A webhook's ``message_id`` as text: a string, or a number (not a boolean)."""
    if isinstance(value, str):
        return value
    if isinstance(value, int | float) and not isinstance(value, bool):
        return str(value)
    return None
