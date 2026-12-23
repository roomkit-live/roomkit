"""Facebook Messenger provider."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.messenger.base import MessengerProvider
from roomkit.providers.messenger.mock import MockMessengerProvider

if TYPE_CHECKING:
    from roomkit.providers.messenger.config import MessengerConfig
    from roomkit.providers.messenger.facebook import FacebookMessengerProvider
    from roomkit.providers.messenger.webhook import parse_messenger_webhook
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "MessengerConfig": "roomkit.providers.messenger.config",
            "FacebookMessengerProvider": "roomkit.providers.messenger.facebook",
            "parse_messenger_webhook": "roomkit.providers.messenger.webhook",
        },
    )

__all__ = [
    "FacebookMessengerProvider",
    "MessengerConfig",
    "MessengerProvider",
    "MockMessengerProvider",
    "parse_messenger_webhook",
]

_deprecate_provider_exports(
    globals(),
    {
        "FacebookMessengerProvider": "roomkit_providers.messenger.facebook.FacebookMessenger",
        "MessengerConfig": "roomkit_providers.messenger.facebook.MessengerConfig",
        "parse_messenger_webhook": "roomkit_providers.messenger.facebook.parse_messenger_webhook",
    },
)
