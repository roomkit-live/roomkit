"""SendGrid provider — sends emails via the SendGrid v3 API."""

from __future__ import annotations

import base64
import time
from typing import Any

import httpx2

from roomkit.models.delivery import ProviderResult
from roomkit.models.event import RoomEvent
from roomkit.providers._url_refusal import masking_url_refusal
from roomkit.providers.email._render import EmailFile, render_email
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
        """Send *event* as one email, every part of a composite in its
        place, in order: a media given by a link written in the bodies, a
        ``data:`` URI's bytes attached, a picture among them shown in the
        HTML by its ``cid:`` (RMK-2415).

        Returns:
            A final refusal before any request: ``empty_message`` for an
            event with nothing to send, ``invalid_media`` for a media no
            email can carry (a reference, RFC §6.4, or a ``data:`` URI that
            does not decode).
        """
        try:
            body = render_email(event.content)
        except ValueError:
            return final_refusal("invalid_media", result_cls=ProviderResult)
        if not body.text and not body.html:
            return final_refusal("empty_message", result_cls=ProviderResult)

        from_email = from_ or self._config.from_email
        from_obj: dict[str, str] = {"email": from_email}
        if self._config.from_name:
            from_obj["name"] = self._config.from_name

        content: list[dict[str, str]] = []
        if body.text:
            content.append({"type": "text/plain", "value": body.text})
        if body.html:
            content.append({"type": "text/html", "value": body.html})

        payload: dict[str, Any] = {
            "personalizations": [{"to": [{"email": to}]}],
            "from": from_obj,
            "subject": subject or "",
            "content": content,
        }
        if body.files:
            payload["attachments"] = [_attachment(file) for file in body.files]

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

    async def close(self) -> None:
        await self._client.aclose()


def _attachment(file: EmailFile) -> dict[str, str]:
    """*file* as SendGrid takes an attachment: a picture the HTML shows by
    its ``cid:`` placed ``inline`` under that id."""
    attachment = {
        "content": base64.b64encode(file.data).decode("ascii"),
        "type": file.mime_type,
        "filename": file.filename,
        "disposition": "inline" if file.content_id else "attachment",
    }
    if file.content_id:
        attachment["content_id"] = file.content_id
    return attachment
