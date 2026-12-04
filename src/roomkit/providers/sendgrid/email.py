"""SendGrid provider — sends emails via the SendGrid v3 API."""

from __future__ import annotations

import time
from typing import Any

import httpx2

from roomkit.models.delivery import ProviderResult
from roomkit.models.event import RichContent, RoomEvent, TextContent
from roomkit.providers._url_refusal import masking_url_refusal
from roomkit.providers.email.base import EmailProvider
from roomkit.providers.http_errors import final_refusal, handle_http_error, parse_sendgrid_error
from roomkit.providers.sendgrid.config import SendGridConfig
from roomkit.providers.utils import http_timeout


class SendGridProvider(EmailProvider):
    """Send-only email provider using the SendGrid v3 Mail Send API."""

    def __init__(self, config: SendGridConfig) -> None:
        self._config = config
        self._client: httpx2.AsyncClient = masking_url_refusal(
            lambda: httpx2.AsyncClient(timeout=http_timeout(config))
        )

    async def send(
        self,
        event: RoomEvent,
        to: str,
        from_: str | None = None,
        subject: str | None = None,
    ) -> ProviderResult:
        body_text, body_html = self._extract_body(event)
        if not body_text and not body_html:
            return final_refusal("empty_message", result_cls=ProviderResult)

        from_email = from_ or self._config.from_email
        from_obj: dict[str, str] = {"email": from_email}
        if self._config.from_name:
            from_obj["name"] = self._config.from_name

        content: list[dict[str, str]] = []
        if body_text:
            content.append({"type": "text/plain", "value": body_text})
        if body_html:
            content.append({"type": "text/html", "value": body_html})

        payload: dict[str, Any] = {
            "personalizations": [{"to": [{"email": to}]}],
            "from": from_obj,
            "subject": subject or "",
            "content": content,
        }

        headers = {
            "Authorization": f"Bearer {self._config.api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }

        try:
            t0 = time.monotonic()
            resp = await self._client.post(
                self._config.base_url,
                json=payload,
                headers=headers,
            )
            send_ms = (time.monotonic() - t0) * 1000

            from roomkit.telemetry.noop import NoopTelemetryProvider

            _tel = getattr(self, "_telemetry", None) or NoopTelemetryProvider()
            _tel.record_metric(
                "roomkit.delivery.send_ms",
                send_ms,
                unit="ms",
                attributes={"provider": "SendGridProvider"},
            )

            resp.raise_for_status()
        except (
            httpx2.TimeoutException,
            httpx2.HTTPStatusError,
            httpx2.HTTPError,
        ) as exc:
            return handle_http_error(exc, httpx2, parse_400=parse_sendgrid_error)

        message_id = resp.headers.get("X-Message-Id")
        return ProviderResult(success=True, provider_message_id=message_id)

    @staticmethod
    def _extract_body(event: RoomEvent) -> tuple[str, str]:
        """Return ``(body_text, body_html)`` from the event content."""
        content = event.content
        if isinstance(content, RichContent):
            return "", content.body
        if isinstance(content, TextContent):
            return content.body, ""
        if hasattr(content, "body"):
            return str(content.body), ""
        return "", ""

    async def close(self) -> None:
        await self._client.aclose()
