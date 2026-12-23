"""Telegram Bot API provider."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.telegram.base import TelegramProvider
from roomkit.providers.telegram.mock import MockTelegramProvider

if TYPE_CHECKING:
    from roomkit.providers.telegram.api import TelegramBotAPI
    from roomkit.providers.telegram.bot import TelegramBotProvider
    from roomkit.providers.telegram.config import TelegramConfig
    from roomkit.providers.telegram.entities import entity_text, mentions_bot
    from roomkit.providers.telegram.update import (
        TelegramCallback,
        TelegramUpdate,
        parse_telegram_callback,
        parse_telegram_update,
    )
    from roomkit.providers.telegram.webhook import (
        TelegramMessageParts,
        parse_telegram_message,
        parse_telegram_webhook,
    )
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "TelegramBotAPI": "roomkit.providers.telegram.api",
            "TelegramBotProvider": "roomkit.providers.telegram.bot",
            "TelegramConfig": "roomkit.providers.telegram.config",
            "entity_text": "roomkit.providers.telegram.entities",
            "mentions_bot": "roomkit.providers.telegram.entities",
            "TelegramCallback": "roomkit.providers.telegram.update",
            "TelegramUpdate": "roomkit.providers.telegram.update",
            "parse_telegram_callback": "roomkit.providers.telegram.update",
            "parse_telegram_update": "roomkit.providers.telegram.update",
            "TelegramMessageParts": "roomkit.providers.telegram.webhook",
            "parse_telegram_message": "roomkit.providers.telegram.webhook",
            "parse_telegram_webhook": "roomkit.providers.telegram.webhook",
        },
    )

__all__ = [
    "MockTelegramProvider",
    "TelegramBotAPI",
    "TelegramBotProvider",
    "TelegramCallback",
    "TelegramConfig",
    "TelegramMessageParts",
    "TelegramProvider",
    "TelegramUpdate",
    "entity_text",
    "mentions_bot",
    "parse_telegram_callback",
    "parse_telegram_message",
    "parse_telegram_update",
    "parse_telegram_webhook",
]

_deprecate_provider_exports(
    globals(),
    {
        "TelegramBotAPI": "roomkit_providers.telegram.botapi.TelegramBotAPI",
        "TelegramBotProvider": "roomkit_providers.telegram.botapi.TelegramBot",
        "TelegramCallback": "roomkit_providers.telegram.TelegramCallback",
        "TelegramConfig": "roomkit_providers.telegram.botapi.TelegramConfig",
        "TelegramMessageParts": "roomkit_providers.telegram.TelegramMessageParts",
        "TelegramUpdate": "roomkit_providers.telegram.TelegramUpdate",
        "entity_text": "roomkit_providers.telegram.botapi.entity_text",
        "mentions_bot": "roomkit_providers.telegram.botapi.mentions_bot",
        "parse_telegram_callback": "roomkit_providers.telegram.botapi.parse_telegram_callback",
        "parse_telegram_message": "roomkit_providers.telegram.botapi.parse_telegram_message",
        "parse_telegram_update": "roomkit_providers.telegram.botapi.parse_telegram_update",
        "parse_telegram_webhook": "roomkit_providers.telegram.botapi.parse_telegram_webhook",
    },
)
