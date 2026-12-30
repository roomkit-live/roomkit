"""Compatibility exports for roomkit-providers."""

from roomkit._provider_migration import require_vendor_package

with require_vendor_package():
    from roomkit_providers.telegram import TelegramCallback as TelegramCallback
    from roomkit_providers.telegram import TelegramUpdate as TelegramUpdate
    from roomkit_providers.telegram.botapi import (
        parse_telegram_callback as parse_telegram_callback,
    )
    from roomkit_providers.telegram.botapi import parse_telegram_update as parse_telegram_update
