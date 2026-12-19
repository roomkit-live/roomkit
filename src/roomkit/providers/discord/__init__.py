"""Discord bot provider."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit.providers.discord.base import DiscordProvider
from roomkit.providers.discord.mock import MockDiscordProvider

if TYPE_CHECKING:
    from roomkit.providers.discord.bot import DiscordBotProvider
    from roomkit.providers.discord.config import DiscordConfig
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "DiscordBotProvider": "roomkit.providers.discord.bot",
            "DiscordConfig": "roomkit.providers.discord.config",
        },
    )

__all__ = [
    "DiscordBotProvider",
    "DiscordConfig",
    "DiscordProvider",
    "MockDiscordProvider",
]
