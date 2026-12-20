"""The messaging providers whose HTTP client RoomKit builds on httpx2, each
built as an integrator builds it, for the tests that walk all of them
(RMK-2376): the proxy environment they build under, and the transport
failures they turn into a result.

Each builds its client when it is built; ``close()`` closes it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from roomkit.providers.http import HTTPProviderConfig, WebhookHTTPProvider
from roomkit.providers.messenger import FacebookMessengerProvider, MessengerConfig
from roomkit.providers.telegram import TelegramBotProvider, TelegramConfig

NUMBER = "+15550001111"

MESSAGING_PROVIDERS: dict[str, Callable[[], Any]] = {
    "messenger": lambda: FacebookMessengerProvider(MessengerConfig(page_access_token="t")),
    "telegram": lambda: TelegramBotProvider(TelegramConfig(bot_token="t")),
    # A public address written as one: the config resolves a name, and the
    # tests run without a network.
    "webhook-http": lambda: WebhookHTTPProvider(
        HTTPProviderConfig(webhook_url="https://93.184.215.14/hook")
    ),
}
