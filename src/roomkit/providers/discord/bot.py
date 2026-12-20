"""Discord delivery through the native gateway owned by the source."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from roomkit.models.delivery import ProviderResult
from roomkit.models.event import ChannelData, RoomEvent
from roomkit.providers._native_delivery import delivery_event, delivery_module
from roomkit.providers.discord.base import DiscordProvider

if TYPE_CHECKING:
    from roomkit.sources.discord import DiscordGatewaySource


class DiscordBotProvider(DiscordProvider):
    """Use a DiscordGatewaySource for outbound messages and reactions."""

    def __init__(self, source: DiscordGatewaySource) -> None:
        self._source = source
        self._telemetry: Any = None
        self._delegate: Any = None

    def _bot(self) -> Any:
        if self._delegate is None:
            module = delivery_module("discord", "bot", "Discord")
            self._delegate = module.DiscordBot(self._source._connection())
        self._delegate._telemetry = self._telemetry
        return self._delegate

    @property
    def name(self) -> str:
        return "discord"

    async def send(self, event: RoomEvent, to: str) -> ProviderResult:
        """Send text, embeds or media in order, replying with the first message."""
        sent = delivery_event(event)
        if event.channel_data and event.channel_data.thread_id:
            sent.channel_data = ChannelData(thread_id=event.channel_data.thread_id)
        return await self._bot().send(sent, to)

    async def send_reaction(self, channel_id: str, message_id: str, emoji: str) -> None:
        """React to a Discord message identified by its channel and message IDs."""
        await self._bot().send_reaction(channel_id, message_id, emoji)

    async def close(self) -> None:
        """Release the bot. The source owns the connection."""
        if self._delegate is not None:
            await self._delegate.close()
