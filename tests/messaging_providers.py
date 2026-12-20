"""The configurable messaging transports in the SDK, each
built as an integrator builds it, for the tests that walk all of them
(RMK-2376): the proxy environment they build under, and the transport
failures they turn into a result.

An explicit transport exercises the SDK adapter. Otherwise the native client is used.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from roomkit.providers.http import HTTPProviderConfig, WebhookHTTPProvider

NUMBER = "+15550001111"

MESSAGING_PROVIDERS: dict[str, Callable[..., Any]] = {
    # A public address written as one: the config resolves a name, and the
    # tests run without a network.
    "webhook-http": lambda transport=None: WebhookHTTPProvider(
        HTTPProviderConfig(webhook_url="https://93.184.215.14/hook"), transport=transport
    ),
}
