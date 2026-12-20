"""Compatibility adapter for the optional native Teams client."""

from __future__ import annotations

from types import ModuleType
from typing import Any

from roomkit.models.delivery import ProviderResult
from roomkit.models.event import ChannelData, DeleteContent, EditContent, RoomEvent, TextContent
from roomkit.providers._native_delivery import delivery_event, delivery_module
from roomkit.providers.teams.base import TeamsProvider
from roomkit.providers.teams.config import TeamsConfig
from roomkit.providers.teams.conversation_store import ConversationReferenceStore
from roomkit.providers.teams.models import TeamsMember
from roomkit.providers.utils import extract_event_text


def _teams() -> ModuleType:
    return delivery_module("teams", "botframework", "Microsoft Teams")


class BotFrameworkTeamsProvider(TeamsProvider):
    """Use the Bot Framework through roomkit-providers.

    The host owns the conversation store. Build a new client when rotating
    credentials. The channel and mock can be used without the native package.
    """

    def __init__(
        self,
        config: TeamsConfig,
        *,
        conversation_store: ConversationReferenceStore | None = None,
    ) -> None:
        module = _teams()
        fields = {name: getattr(config, name) for name in TeamsConfig.model_fields}
        self._delegate = module.BotFrameworkTeams(
            module.TeamsConfig(**fields), conversation_store=conversation_store
        )

    @property
    def conversation_store(self) -> ConversationReferenceStore:
        """The conversation references kept for proactive delivery."""
        return self._delegate.conversation_store

    async def get_member(
        self,
        activity: dict[str, Any],
        member_id: str,
    ) -> TeamsMember | None:
        """Read one member from a verified activity, or None if unavailable."""
        return await self._delegate.get_member(activity, member_id)

    async def list_members(
        self,
        activity: dict[str, Any],
        *,
        max_count: int | None = None,
    ) -> list[TeamsMember]:
        """Read up to max_count members, keeping completed pages on failure."""
        return await self._delegate.list_members(activity, max_count=max_count)

    @property
    def changes_by_provider_message_id(self) -> bool:
        """Edit and delete activities by the identifiers returned by the connector."""
        return self._delegate.changes_by_provider_message_id

    async def send(self, event: RoomEvent, to: str) -> ProviderResult:
        """Send a message in its thread or change activities by their Teams IDs."""
        self._delegate._telemetry = getattr(self, "_telemetry", None)
        content = event.content
        if not isinstance(content, EditContent | DeleteContent):
            content = TextContent(body=extract_event_text(event))
        sent = delivery_event(event, content=content)
        if event.channel_data and event.channel_data.thread_id:
            sent.channel_data = ChannelData(thread_id=event.channel_data.thread_id)
        return await self._delegate.send(sent, to)

    async def save_conversation_reference(self, activity_dict: dict[str, Any]) -> None:
        """Keep the routing information from a verified activity for later replies."""
        await self._delegate.save_conversation_reference(activity_dict)

    async def create_personal_conversation(
        self,
        service_url: str,
        user_id: str,
        *,
        tenant_id: str | None = None,
    ) -> str:
        """Open a private chat, save its reference and return the conversation ID."""
        return await self._delegate.create_personal_conversation(
            service_url, user_id, tenant_id=tenant_id
        )

    async def create_channel_conversation(
        self,
        service_url: str,
        channel_id: str,
        *,
        tenant_id: str | None = None,
    ) -> str:
        """Start a channel conversation, save its reference and return its ID."""
        return await self._delegate.create_channel_conversation(
            service_url, channel_id, tenant_id=tenant_id
        )

    def verify_signature(
        self,
        payload: bytes,
        signature: str,
    ) -> bool:
        """Verify the raw request body and Authorization header before processing an activity.

        This synchronous call can fetch Microsoft's signing keys. In an
        asynchronous handler, call it with ``asyncio.to_thread`` before
        saving a conversation reference or dispatching a message."""
        return self._delegate.verify_signature(payload, signature)

    async def close(self) -> None:
        """Release the connector and the reference to the conversation store."""
        await self._delegate.close()
