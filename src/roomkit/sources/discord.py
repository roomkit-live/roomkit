"""Discord gateway compatibility surface over the optional native client."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from types import ModuleType
from typing import Any

from roomkit.models.delivery import InboundMessage
from roomkit.providers._native_delivery import delivery_module
from roomkit.providers.discord.config import DiscordConfig
from roomkit.sources.base import BaseSourceProvider, EmitCallback, SourceHealth, SourceStatus

DiscordMessageParser = Callable[[Any, int | None], InboundMessage | None]
DiscordEventCallback = Callable[[dict[str, str]], Awaitable[None] | None]


def _discord() -> ModuleType:
    return delivery_module("discord", "bot", "Discord")


def parse_discord_message(
    message: Any,
    channel_id: str,
    *,
    bot_user_id: int | None = None,
    ignore_bots: bool = True,
) -> InboundMessage | None:
    """Read a Discord message, ignoring empty messages and the bot's own posts."""
    parsed = _discord().parse_discord_message(
        message, channel_id, bot_user_id=bot_user_id, ignore_bots=ignore_bots
    )
    if parsed is not None:
        # Application-supplied message objects may use non-string labels.
        # The native wire reader only has text fields for both names.
        author = getattr(message, "author", None)
        parsed.metadata["author_name"] = getattr(author, "display_name", None) or getattr(
            author, "name", ""
        )
        parsed.metadata["channel_name"] = (
            getattr(getattr(message, "channel", None), "name", "") or ""
        )
    return parsed


def default_message_parser(channel_id: str, *, ignore_bots: bool = True) -> DiscordMessageParser:
    """Bind the message reader to one RoomKit channel."""

    def parse(message: Any, bot_user_id: int | None) -> InboundMessage | None:
        return parse_discord_message(
            message, channel_id, bot_user_id=bot_user_id, ignore_bots=ignore_bots
        )

    return parse


class DiscordGatewaySource(BaseSourceProvider):
    """Emit messages from Discord and pass reaction changes to `on_event`.

    The optional binding is loaded on first use. A custom parser receives
    the native provider's DiscordMessage view and the bot's user ID.
    """

    def __init__(
        self,
        config: DiscordConfig,
        channel_id: str = "discord",
        *,
        parser: DiscordMessageParser | None = None,
        on_event: DiscordEventCallback | None = None,
    ) -> None:
        super().__init__()
        self._config = config
        self._channel_id = channel_id
        self._parser = parser
        self._on_event = on_event
        self._gateway: Any = None
        self._starts = 0

    def _connection(self) -> Any:
        if self._gateway is None:
            module = _discord()
            fields = {name: getattr(self._config, name) for name in DiscordConfig.model_fields}
            gateway = module.DiscordGateway(
                module.DiscordConfig(**fields),
                channel_id=self._channel_id,
                parser=self._parser,
                on_event=self._on_event,
            )
            # Keep RoomKit's source notifications on the registered adapter.
            gateway._watch_status(self._set_status)
            self._gateway = gateway
        return self._gateway

    @property
    def client(self) -> Any:
        """The active native DiscordGateway, or None. Use DiscordBotProvider to send."""
        if self._starts and self.status in (SourceStatus.CONNECTING, SourceStatus.CONNECTED):
            return self._gateway
        return None

    @property
    def name(self) -> str:
        return f"discord:{self._channel_id}"

    async def start(self, emit: EmitCallback) -> None:
        """Run until the gateway is stopped or the connection fails."""
        gateway = self._connection()
        self._starts += 1
        try:
            await gateway.start(emit)
        finally:
            self._starts -= 1

    async def healthcheck(self) -> SourceHealth:
        """Read message counts and connection details from the gateway."""
        if self._gateway is None:
            return await super().healthcheck()
        return await self._gateway.healthcheck()

    async def stop(self) -> None:
        """Stop the shared gateway and release its connection."""
        if self._gateway is not None:
            await self._gateway.stop()
        await super().stop()
