"""Elastic Email provider — sends emails via the Elastic Email v2 API."""

from __future__ import annotations

import re
import time
from typing import Any

import httpx2

from roomkit.models.delivery import ProviderResult
from roomkit.models.event import RoomEvent
from roomkit.providers._url_refusal import masking_url_refusal
from roomkit.providers.elasticemail.config import ElasticEmailConfig
from roomkit.providers.email._render import EmailBody, render_email
from roomkit.providers.email.base import EmailProvider
from roomkit.providers.http_errors import final_refusal, handle_http_error
from roomkit.providers.utils import http_timeout

# The form field Elastic Email's own v2 client names every file it attaches
# under (ElasticEmail.WebApiClient-csharp, ApiUtilities.HttpPostFile): the
# file's name is its part's filename. ``attachments`` is no file: v2 reads it
# as the names of files uploaded beforehand.
_FILE_FIELD = "filefoobarname"

# What a form part's header cannot hold, as httpx2 refuses it: a control
# character but a tab.
_HEADER_CONTROL = re.compile(r"[\x00-\x08\x0a-\x1f\x7f]")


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
        """Send *event* as one email, every part of a composite in its
        place, in order: a media given by a link written in the bodies, a
        ``data:`` URI's bytes attached as a file of the form, which the
        request then sends as ``multipart/form-data`` (RMK-2415).

        Returns:
            A final refusal before any request: ``empty_message`` for an
            event with nothing to send, ``invalid_media`` for a media no
            email can carry (a reference, RFC §6.4, a ``data:`` URI that
            does not decode, or one whose media type holds a control
            character, which no form part's header can).
        """
        try:
            body = _rendered(event)
        except ValueError:
            return final_refusal("invalid_media", result_cls=ProviderResult)
        if not body.text and not body.html:
            return final_refusal("empty_message", result_cls=ProviderResult)

        # NOTE: Elastic Email v2 API requires the key as a form parameter.
        # This means the key may appear in proxy/application access logs.
        # Consider using the v4 API with Authorization headers for production.
        data: dict[str, Any] = {
            "apikey": self._config.api_key.get_secret_value(),
            "from": from_ or self._config.from_email,
            "to": to,
            "subject": subject or "",
            "bodyText": body.text,
            "bodyHtml": body.html,
            "isTransactional": str(self._config.is_transactional).lower(),
        }
        if self._config.from_name:
            data["fromName"] = self._config.from_name

        try:
            t0 = time.monotonic()
            files = [(_FILE_FIELD, (f.filename, f.data, f.mime_type)) for f in body.files]
            resp = await self._client.post(self._config.base_url, data=data, files=files or None)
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

    async def close(self) -> None:
        await self._client.aclose()


def _rendered(event: RoomEvent) -> EmailBody:
    """*event* as Elastic Email takes it: a ``data:`` picture attached as any
    other file, since Elastic Email documents no way to show an attached
    file in the HTML.

    Raises:
        ValueError: A media no email can carry, or a file whose media type
            no form part's header can hold.
    """
    body = render_email(event.content, inline_pictures=False)
    if any(_HEADER_CONTROL.search(file.mime_type) for file in body.files):
        raise ValueError("a media type holding a control character")
    return body
