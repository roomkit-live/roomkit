"""Event-driven message sources for RoomKit."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.sources.base import (
    BaseSourceProvider,
    EmitCallback,
    SourceDecision,
    SourceDelivery,
    SourceHealth,
    SourceProvider,
    SourceStatus,
)

if TYPE_CHECKING:
    from roomkit_providers.whatsapp.personal import WhatsAppPersonalSourceProvider

    from roomkit.sources.buzz import (
        KIND_HUDDLE_STARTED,
        BuzzRelaySource,
        huddle_announcement_parser,
        parse_buzz_event,
    )
    from roomkit.sources.discord import DiscordGatewaySource, parse_discord_message
    from roomkit.sources.sse import SSESource
    from roomkit.sources.websocket import WebSocketSource
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "BuzzRelaySource": "roomkit.sources.buzz",
            "DiscordGatewaySource": "roomkit.sources.discord",
            "KIND_HUDDLE_STARTED": "roomkit.sources.buzz",
            "SSESource": "roomkit.sources.sse",
            "WebSocketSource": "roomkit.sources.websocket",
            "WhatsAppPersonalSourceProvider": "roomkit_providers.whatsapp.personal",
            "huddle_announcement_parser": "roomkit.sources.buzz",
            "parse_buzz_event": "roomkit.sources.buzz",
            "parse_discord_message": "roomkit.sources.discord",
        },
    )

__all__ = [
    "BaseSourceProvider",
    "EmitCallback",
    "SourceDecision",
    "SourceDelivery",
    "SourceHealth",
    "SourceProvider",
    "SourceStatus",
    # Lazy imports for optional sources
    "WebSocketSource",
    "SSESource",
    "WhatsAppPersonalSourceProvider",
    "DiscordGatewaySource",
    "BuzzRelaySource",
    # The parsers a source takes as ``parser=``
    "KIND_HUDDLE_STARTED",
    "huddle_announcement_parser",
    "parse_buzz_event",
    "parse_discord_message",
]

_deprecate_provider_exports(
    globals(),
    {
        "SSESource": "roomkit_providers.sources.SSESource",
        "WebSocketSource": "roomkit_providers.sources.WebSocketSource",
        "huddle_announcement_parser": "roomkit_providers.voice.huddle_announcement_parser",
        "KIND_HUDDLE_STARTED": "roomkit_providers.voice.KIND_HUDDLE_STARTED",
        "BuzzRelaySource": "roomkit_providers.buzz.relay.BuzzRelay",
        "DiscordGatewaySource": "roomkit_providers.discord.bot.DiscordGateway",
        "WhatsAppPersonalSourceProvider": (
            "roomkit_providers.whatsapp.personal.WhatsAppPersonalSourceProvider"
        ),
        "parse_buzz_event": "roomkit_providers.buzz.relay.parse_buzz_event",
        "parse_discord_message": "roomkit_providers.discord.bot.parse_discord_message",
    },
)
