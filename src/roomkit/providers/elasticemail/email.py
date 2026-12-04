"""Elastic Email provider — sends emails via the Elastic Email v2 API."""

from __future__ import annotations

import time
from typing import Any

import httpx2

from roomkit.models.delivery import ProviderResult
from roomkit.models.event import RichContent, RoomEvent, TextContent
from roomkit.providers._url_refusal import masking_url_refusal
from roomkit.providers.elasticemail.config import ElasticEmailConfig
from roomkit.providers.email.base import EmailProvider
from roomkit.providers.http_errors import final_refusal, handle_http_error
from roomkit.providers.utils import http_timeout


class ElasticEmailProvider(EmailProvider):
    """Send-only email provider using the Elastic Email REST API."""

    def __init__(self, config: ElasticEmailConfig) -> None:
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

        # NOTE: Elastic Email v2 API requires the key as a form parameter.
        # This means the key may appear in proxy/application access logs.
        # Consider using the v4 API with Authorization headers for production.
        data: dict[str, Any] = {
            "apikey": self._config.api_key.get_secret_value(),
            "from": from_ or self._config.from_email,
            "to": to,
            "subject": subject or "",
            "bodyText": body_text,
            "bodyHtml": body_html,
            "isTransactional": str(self._config.is_transactional).lower(),
        }
        if self._config.from_name:
            data["fromName"] = self._config.from_name

        try:
            t0 = time.monotonic()
            resp = await self._client.post(self._config.base_url, data=data)
            resp.raise_for_status()
            send_ms = (time.monotonic() - t0) * 1000
            result = resp.json()

            from roomkit.telemetry.noop import NoopTelemetryProvider

            _tel = getattr(self, "_telemetry", None) or NoopTelemetryProvider()
            _tel.record_metric(
                "roomkit.delivery.send_ms",
                send_ms,
                unit="ms",
                attributes={"provider": "ElasticEmailProvider"},
            )
        except (
            httpx2.TimeoutException,
            httpx2.HTTPStatusError,
            httpx2.HTTPError,
        ) as exc:
            return handle_http_error(exc, httpx2)

        return self._parse_response(result)

    @staticmethod
    def _parse_response(data: dict[str, Any]) -> ProviderResult:
        if data.get("success"):
            return ProviderResult(
                success=True,
                provider_message_id=data.get("data", {}).get("transactionid"),
            )
        return ProviderResult(
            success=False,
            error=data.get("error", "unknown_error"),
        )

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
