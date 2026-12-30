"""Compatibility exports for roomkit-providers."""

from roomkit._provider_migration import require_vendor_package

with require_vendor_package():
    from roomkit_providers.telegram import TelegramMessageParts as TelegramMessageParts
    from roomkit_providers.telegram.botapi import parse_telegram_message as parse_telegram_message
    from roomkit_providers.telegram.botapi import parse_telegram_webhook as parse_telegram_webhook
