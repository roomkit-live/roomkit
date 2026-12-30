"""Shared boundary for optional messaging and email delivery."""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import Any, Literal

from pydantic import BaseModel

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
from roomkit.providers._native_config import provider_config


def delivery_module(kind: str, vendor: str, label: str) -> ModuleType:
    """Resolve the client or webhook reader requested through an SDK alias."""
    path = f"roomkit_providers.{kind}.{vendor}"
    try:
        return import_module(path)
    except ModuleNotFoundError as exc:
        if exc.name not in {"roomkit_providers", f"roomkit_providers.{kind}", path}:
            raise
        raise ImportError(
            f"{label} requires roomkit-providers. Run pip install 'roomkit-providers>=0.32.0'."
        ) from exc


def messaging_provider(
    kind: Literal["sms", "rcs"],
    vendor: str,
    config_type: type[BaseModel],
    config: BaseModel,
    **options: Any,
) -> Any:
    """Build the matching native client without passing application-only settings."""
    module = delivery_module(kind, vendor.lower(), vendor)
    settings = provider_config(config_type, config)
    return getattr(module, vendor + kind.upper())(settings, **options)


def _delivery_content(content: EventContent) -> EventContent:
    """Keep only the fields used for text and media delivery, including inside composites."""
    match content:
        case CompositeContent(parts=parts):
            return CompositeContent(parts=[_delivery_content(part) for part in parts])
        case RichContent():
            return RichContent(
                body=content.body, format=content.format, plain_text=content.plain_text
            )
        case MediaContent():
            return content.model_copy(update={"size_bytes": None})
        case TextContent() | SystemContent() | TemplateContent():
            return TextContent(body=content.body or "")
        case _:
            # An entirely empty message is refused before the provider makes a request.
            return TextContent(body="")


def delivery_event(event: RoomEvent, *, content: EventContent | None = None) -> RoomEvent:
    """Keep local objects and optional routing identifiers out of the native payload."""
    return RoomEvent(
        id=event.id,
        room_id=event.room_id,
        created_at=event.created_at,
        source=EventSource(
            channel_id=event.source.channel_id,
            channel_type=event.source.channel_type,
            direction=event.source.direction,
        ),
        content=_delivery_content(event.content) if content is None else content,
    )
