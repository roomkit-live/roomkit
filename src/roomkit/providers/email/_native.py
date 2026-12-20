"""Shared delivery for the SDK's optional email providers."""

from __future__ import annotations

from importlib import import_module
from types import ModuleType

from roomkit.models.delivery import ProviderResult
from roomkit.models.event import (
    CompositeContent,
    EventContent,
    EventSource,
    MediaContent,
    RichContent,
    RoomEvent,
    SystemContent,
    TemplateContent,
    TextContent,
)
from roomkit.providers.email.base import EmailProvider


def email_module(vendor: str, label: str) -> ModuleType:
    """Resolve the optional binding after the SDK configuration is importable.

    The 0.2.0 wheel itself imports the configuration from the SDK.
    """
    path = f"roomkit_providers.email.{vendor}"
    try:
        return import_module(path)
    except ModuleNotFoundError as exc:
        if exc.name not in {"roomkit_providers", "roomkit_providers.email", path}:
            raise
        raise ImportError(
            f"{label} requires roomkit-providers. Run pip install 'roomkit-providers>=0.2.0'."
        ) from exc


def _mail_content(content: EventContent) -> EventContent:
    """Keep only the fields used in an email, including inside composites."""
    if isinstance(content, CompositeContent):
        return CompositeContent(parts=[_mail_content(part) for part in content.parts])
    if isinstance(content, RichContent):
        return RichContent(body=content.body, format=content.format, plain_text=content.plain_text)
    if isinstance(content, MediaContent):
        return content.model_copy(update={"size_bytes": None})
    if isinstance(content, (TextContent, SystemContent, TemplateContent)):
        return TextContent(body=content.body or "")
    # Unsupported parts contribute nothing. An entirely empty message is
    # refused by the native provider before it makes a request.
    return TextContent(body="")


class NativeEmailProvider(EmailProvider):
    """Delegate delivery and cleanup without exposing the native package at import time."""

    _delegate: EmailProvider

    async def send(
        self,
        event: RoomEvent,
        to: str,
        from_: str | None = None,
        subject: str | None = None,
    ) -> ProviderResult:
        """Deliver one event with the channel's current telemetry provider."""
        self._delegate._telemetry = self._telemetry
        # The binding serializes a whole event. Keep local Python objects
        # and optional routing identifiers out of the delivery payload.
        message = RoomEvent(
            id=event.id,
            room_id=event.room_id,
            created_at=event.created_at,
            source=EventSource(
                channel_id=event.source.channel_id,
                channel_type=event.source.channel_type,
                direction=event.source.direction,
            ),
            content=_mail_content(event.content),
        )
        return await self._delegate.send(message, to, from_, subject)

    async def close(self) -> None:
        """Release the native provider's resources."""
        await self._delegate.close()
