"""Compatibility constructor for native Telegram delivery."""

from roomkit._provider_migration import require_vendor_package
from roomkit.providers._native_config import provider_config
from roomkit.providers.telegram.api import TelegramBotAPI
from roomkit.providers.telegram.config import TelegramConfig

with require_vendor_package():
    from roomkit_providers.telegram.botapi import TelegramBot


class TelegramBotProvider(TelegramBot, TelegramBotAPI):
    """Preserve the TelegramBotAPI relationship and support extended configurations."""

    def __init__(self, config: TelegramConfig) -> None:
        super().__init__(provider_config(TelegramConfig, config))
