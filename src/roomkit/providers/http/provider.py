"""Generic HTTP webhook provider — POSTs events to a configurable URL."""

from __future__ import annotations

from typing import Any

import httpx2

from roomkit._provider_migration import require_provider_adapters
from roomkit.models.delivery import ProviderResult
from roomkit.models.event import RoomEvent
from roomkit.providers._native_delivery import delivery_module
from roomkit.providers._url_refusal import validate_environment_proxies
from roomkit.providers.http.base import HTTPProvider
from roomkit.providers.http.config import HTTPProviderConfig
from roomkit.providers.utils import refuse_httpx_transport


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
        if transport is None:
            validate_environment_proxies()
        module = delivery_module("http", "webhook", "HTTP webhook delivery")
        require_provider_adapters()
        # The binding accepts exact configuration types. Keep application
        # fields on the SDK instance for subclasses that shape a request.
        fields = {k: getattr(config, k) for k in HTTPProviderConfig.model_fields}
        self._native = module.WebhookHTTP(module.HTTPProviderConfig(**fields), transport=transport)
        if type(self).build_payload is not WebhookHTTPProvider.build_payload:
            self._native.build_payload = self.build_payload
        if type(self).build_headers is not WebhookHTTPProvider.build_headers:
            self._native.build_headers = self.build_headers

    @property
    def config(self) -> HTTPProviderConfig:
        """The provider's configuration: the URL, the secret, the headers."""
        return self._config

    async def send(self, event: RoomEvent, to: str) -> ProviderResult:
        self._native._telemetry = getattr(self, "_telemetry", None)
        return await self._native.send(event, to)

    def build_payload(self, event: RoomEvent, to: str, text: str) -> dict[str, Any]:
        """Return the default message envelope, including from an override."""
        return type(self._native).build_payload(self._native, event, to, text)

    def build_headers(self, body: str) -> dict[str, str]:
        """Build headers with the same provider that signs the request."""
        return type(self._native).build_headers(self._native, body)

    async def close(self) -> None:
        await self._native.close()
