"""Generic HTTP webhook provider."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.http.base import HTTPProvider
from roomkit.providers.http.mock import MockHTTPProvider

if TYPE_CHECKING:
    from roomkit.providers.http.config import HTTPProviderConfig
    from roomkit.providers.http.provider import WebhookHTTPProvider
    from roomkit.providers.http.webhook import parse_http_webhook
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "HTTPProviderConfig": "roomkit.providers.http.config",
            "WebhookHTTPProvider": "roomkit.providers.http.provider",
            "parse_http_webhook": "roomkit.providers.http.webhook",
        },
    )

__all__ = [
    "HTTPProvider",
    "HTTPProviderConfig",
    "MockHTTPProvider",
    "WebhookHTTPProvider",
    "parse_http_webhook",
]

_deprecate_provider_exports(
    globals(),
    {
        "HTTPProviderConfig": "roomkit_providers.http.webhook.HTTPProviderConfig",
        "WebhookHTTPProvider": "roomkit_providers.http.webhook.WebhookHTTP",
        "parse_http_webhook": "roomkit_providers.http.webhook.parse_http_webhook",
    },
)
