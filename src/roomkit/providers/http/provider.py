"""Generic HTTP webhook provider — POSTs events to a configurable URL."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from typing import Any
from urllib.request import getproxies

import httpx2

from roomkit.models.delivery import ProviderResult
from roomkit.models.event import RoomEvent
from roomkit.providers._native_delivery import delivery_module
from roomkit.providers._url_refusal import masking_url_refusal, without_refused_url_pieces
from roomkit.providers.http.base import HTTPProvider
from roomkit.providers.http.config import HTTPProviderConfig
from roomkit.providers.http_errors import final_refusal, handle_http_error
from roomkit.providers.utils import extract_event_text as _extract_event_text
from roomkit.providers.utils import http_timeout, refuse_httpx_transport


class WebhookHTTPProvider(HTTPProvider):
    """HTTP provider that POSTs JSON payloads to a webhook URL.

    By default the native webhook in ``roomkit-providers`` delivers the
    message. Recreate it after changing the endpoint or credentials.
    An explicit ``transport`` owns the connection instead. This preserves
    the application's address policy (for example, pinning on connect)
    and lets tests provide an ``httpx2.MockTransport``. A transport built
    on ``httpx`` raises ``TypeError``.

    A subclass shapes what is sent by overriding :meth:`build_payload` (the
    JSON body: a Slack or Teams rendering, say) and :meth:`build_headers` (a
    signature scheme of its own), and reads its settings through
    :attr:`config`.
    """

    def __init__(
        self,
        config: HTTPProviderConfig,
        *,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        refuse_httpx_transport(transport, type(self).__name__)
        self._config = config
        self._client: httpx2.AsyncClient | None = None
        self._native: Any = None
        if transport is not None:
            self._client = masking_url_refusal(
                lambda: httpx2.AsyncClient(timeout=http_timeout(config), transport=transport)
            )
            return

        _validate_environment_proxies()
        module = delivery_module("http", "webhook", "HTTP webhook delivery")
        # The binding accepts exact configuration types. Keep application
        # fields on the SDK instance for subclasses that shape a request.
        fields = {k: getattr(config, k) for k in HTTPProviderConfig.model_fields}
        self._native = module.WebhookHTTP(module.HTTPProviderConfig(**fields))
        if type(self).build_payload is not WebhookHTTPProvider.build_payload:
            self._native.build_payload = self.build_payload
        if type(self).build_headers is not WebhookHTTPProvider.build_headers:
            self._native.build_headers = self.build_headers

    @property
    def config(self) -> HTTPProviderConfig:
        """The provider's configuration: the URL, the secret, the headers."""
        return self._config

    async def send(self, event: RoomEvent, to: str) -> ProviderResult:
        if self._client is None:
            self._native._telemetry = getattr(self, "_telemetry", None)
            return await self._native.send(event, to)
        return await self._send_via_transport(self._client, event, to)

    async def _send_via_transport(
        self, client: httpx2.AsyncClient, event: RoomEvent, to: str
    ) -> ProviderResult:
        """Send only through the transport the application supplied."""
        text = self._extract_text(event)
        if not text:
            return final_refusal("empty_message", result_cls=ProviderResult)

        payload = self.build_payload(event, to, text)
        body = json.dumps(payload)
        headers = self.build_headers(body)

        try:
            t0 = time.monotonic()
            resp = await client.post(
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
            httpx2.TimeoutException,
            httpx2.HTTPStatusError,
            httpx2.HTTPError,
        ) as exc:
            return handle_http_error(exc, httpx2)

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
        if self._client is not None:
            await self._client.aclose()
        else:
            await self._native.close()


def _validate_environment_proxies() -> None:
    """Preserve the SDK's masked httpx2 exceptions for invalid proxy URLs."""
    try:
        _read_proxies()
    except (httpx2.InvalidURL, ValueError) as exc:
        # Even an innocuous error can capture credentials from another
        # proxy in the reader's locals. Always detach its traceback.
        refusal = type(exc)(without_refused_url_pieces(str(exc)))
    else:
        return
    raise refusal


def _read_proxies() -> None:
    proxies = getproxies()
    if "*" in (part.strip() for part in proxies.get("no", "").split(",")):
        return
    for scheme in ("http", "https", "all"):
        if address := proxies.get(scheme):
            url = address if "://" in address else f"http://{address}"
            httpx2.Proxy(url)


def _id_text(value: Any) -> str | None:
    """A webhook's ``message_id`` as text: a string, or a number (not a boolean)."""
    if isinstance(value, str):
        return value
    if isinstance(value, int | float) and not isinstance(value, bool):
        return str(value)
    return None
