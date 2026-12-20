"""Compatibility entry point for Telegram message delivery."""

from __future__ import annotations

from roomkit.models.delivery import ProviderResult
from roomkit.models.event import (
    CompositeContent,
    EditContent,
    EventContent,
    MediaContent,
    RichContent,
    RoomEvent,
    SystemContent,
    TemplateContent,
    TextContent,
    ToolCallContent,
)
from roomkit.providers._native_delivery import delivery_event
from roomkit.providers.http_errors import final_refusal
from roomkit.providers.telegram.api import TelegramBotAPI
from roomkit.providers.telegram.base import TelegramProvider


def _content(content: EventContent) -> EventContent:
    """Keep Telegram's native parts, excluding application-only objects."""
    match content:
        case CompositeContent(parts=parts):
            return CompositeContent(parts=[_content(part) for part in parts])
        case MediaContent():
            return content.model_copy(update={"size_bytes": None})
        case RichContent():
            keys = ("text", "callback_data", "url")
            buttons = [{k: b[k] for k in keys if k in b} for b in content.buttons]
            return content.model_copy(update={"buttons": buttons, "cards": []})
        case SystemContent() | TemplateContent():
            return TextContent(body=content.body or "")
        case ToolCallContent():
            return TextContent(body="")
        case _:
            return content


class TelegramBotProvider(TelegramBotAPI, TelegramProvider):
    """Send messages through the optional roomkit-providers Telegram client."""

    _client_type = "TelegramBot"

    @property
    def changes_by_provider_message_id(self) -> bool:
        """Edit and delete messages by the IDs returned from delivery."""
        return True

    async def send(self, event: RoomEvent, to: str) -> ProviderResult:
        """Send one event, retaining accepted IDs if a later part fails."""
        client = self._client()
        content = event.content
        if isinstance(content, EditContent) and not isinstance(content.new_content, TextContent):
            return final_refusal("unsupported_change", result_cls=ProviderResult)
        return await client.send(delivery_event(event, content=_content(content)), to)

    def verify_signature(self, payload: bytes, signature: str) -> bool:
        """Check X-Telegram-Bot-Api-Secret-Token against the last accepted secret."""
        return self._delegate.verify_signature(payload, signature)
