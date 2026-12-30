"""Preserve the SDK's public destination policy on the native webhook settings."""

from pydantic import field_validator

from roomkit._provider_migration import require_vendor_package
from roomkit.providers.url_safety import validate_public_url

with require_vendor_package():
    from roomkit_providers.http.webhook import HTTPProviderConfig as _Config


class HTTPProviderConfig(_Config):
    """Reject private and reserved webhook destinations before delivery."""

    @field_validator("webhook_url")
    @classmethod
    def validate_webhook_url(cls, v: str) -> str:
        """Reject webhook URLs pointing to private/reserved hosts.

        Resolves every A/AAAA record at validation time and rejects any
        URL whose host (literal or DNS-resolved) lands in loopback,
        private, link-local, reserved, multicast, or unspecified space.
        Numeric IPv4 forms (``127.1``, ``2130706433``, ``0x7f000001``)
        and the trailing-dot DNS form (``localhost.``) are normalized
        before the check.

        Note: DNS rebinding between validation and HTTP request is not
        defended against here — see :mod:`roomkit.providers.url_safety`
        for the rationale; ``WebhookHTTPProvider(config, transport=...)``
        is where a caller puts a transport that pins on connect.
        """
        try:
            return validate_public_url(v)
        except ValueError as exc:
            raise ValueError(f"webhook_url rejected: {exc}") from None
