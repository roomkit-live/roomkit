"""Telegram webhook parsing helpers.

Two layers, deliberately separate. :func:`parse_telegram_message` reads a
Telegram ``message`` and says what it contains — nothing more.
:func:`parse_telegram_webhook` builds an :class:`InboundMessage` on top of it,
and in doing so decides that the sender is ``message.from.id``.

That decision is not universal. Under a one-bot-per-user model a direct message
belongs to the bot's owner, not to the Telegram account that typed it, and a
consumer holding that rule needs the payload without the attribution. Reading a
media file's ``file_id`` must not cost anyone their identity model — hence the
lower layer being public.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from roomkit.models.delivery import InboundMessage
from roomkit.models.event import LocationContent, TextContent
from roomkit.providers.telegram.api import _telegram


@dataclass(frozen=True)
class TelegramMessageParts:
    """What a Telegram ``message`` carries, before anyone decides who sent it.

    Attributes:
        content: The message content — text, a caption for media (empty when
            there is none), or a location.
        metadata: ``chat_id`` and ``date``, plus ``file_id``, ``media_type``
            and whichever of ``duration``, ``mime_type``, ``file_name``,
            ``file_size`` Telegram supplied for a media message.
        message_id: Telegram's message id, as a string.
        sender_id: The Telegram account that typed it. Offered, not imposed —
            a consumer is free to attribute the message to someone else. It is
            required rather than defaulted so that an unattributed instance is
            something you write on purpose, not something you forget.
        entities: The message's entities — ``caption_entities`` for media,
            since a caption's markup is carried under its own key. Their
            offsets count UTF-16 code units;
            :func:`~roomkit.providers.telegram.entities.entity_text` is what
            slices by them correctly.
        reply_to_message_id: The message this one replies to, or None. What
            ties an answer to the question it answers, when the question was
            asked with a ``force_reply`` prompt.
        media_group_id: Shared by the several messages Telegram splits one
            album into, or None. Messages carrying it are one post, delivered
            as many.
    """

    content: TextContent | LocationContent
    metadata: dict[str, Any]
    message_id: str
    sender_id: str
    entities: list[dict[str, Any]]
    reply_to_message_id: str | None
    media_group_id: str | None


def _message_for_reader(msg: dict[str, Any]) -> dict[str, Any]:
    """Preserve identifiers the 0.2.0 reader converts to text via JSON."""
    if not isinstance(msg, dict):
        return msg
    fields = msg.copy()
    for field in ("message_id", "media_group_id"):
        if type(msg.get(field)) is int:
            fields[field] = str(msg[field])
    for key, field in (("from", "id"), ("chat", "id"), ("reply_to_message", "message_id")):
        obj = msg.get(key)
        if isinstance(obj, dict) and type(obj.get(field)) is int:
            fields[key] = {**obj, field: str(obj[field])}
    return fields


def _metadata(msg: dict[str, Any], parsed: dict[str, Any]) -> dict[str, Any]:
    """Copy pass-through values without rounding large integers on 0.2.0."""
    result = parsed.copy()
    if "date" in msg:
        result["date"] = deepcopy(msg["date"])
    if "media_type" in parsed:
        media = msg.get(parsed["media_type"])
        if isinstance(media, list) and media:
            media = media[-1]
        if isinstance(media, dict):
            for key in ("duration", "file_size", "file_name", "mime_type"):
                if key in parsed and key in media:
                    result[key] = deepcopy(media[key])
    return result


def parse_telegram_message(msg: dict[str, Any]) -> TelegramMessageParts | None:
    """Read a Telegram ``message`` object into its parts, attributing nothing.

    This is the layer to use when your identity model is not Telegram's — it
    hands back what the message says and leaves who sent it to you.
    :func:`parse_telegram_webhook` is this function plus the ordinary
    attribution.

    Text, media (``photo``, ``voice``, ``audio``, ``video_note``, ``video``,
    ``document``) and ``location`` are understood; anything else — a sticker,
    a poll — returns None.

    Args:
        msg: The ``message`` object of a Telegram Update, not the Update itself.

    Returns:
        The message's parts, or None if it carries no content this understands.
    """
    parts = _telegram().parse_telegram_message(_message_for_reader(msg))
    if parts is None:
        return None
    data = vars(parts).copy()
    data["metadata"] = _metadata(msg, parts.metadata)
    if parts.entities:
        entities = msg.get("entities") or msg["caption_entities"]
        data["entities"] = [deepcopy(item) for item in entities if isinstance(item, dict)]
    return TelegramMessageParts(**data)


def parse_telegram_webhook(
    payload: dict[str, Any],
    channel_id: str,
) -> list[InboundMessage]:
    """Convert a Telegram Update payload into InboundMessages.

    Telegram sends one update at a time (unless using ``getUpdates``).
    Only ``message`` updates are processed; edits, channel posts, and
    callback queries are silently skipped.

    Content is read by :func:`parse_telegram_message`; what this adds is the
    attribution — the sender is the Telegram account that typed the message. A
    consumer whose identity model differs should call that function directly
    rather than unpick the result here.

    Media messages — ``photo``, ``voice``, ``audio``, ``video_note``,
    ``video`` and ``document`` — store their ``file_id`` in metadata along
    with a ``media_type`` naming the kind, plus whichever of ``duration``,
    ``mime_type``, ``file_name`` and ``file_size`` Telegram supplied. The
    body is the caption, and is empty when there is none. Callers resolve
    the ``file_id`` to bytes via :meth:`TelegramBotProvider.get_file` and
    :meth:`TelegramBotProvider.download_file`.
    """
    if not isinstance(payload, dict):
        return []
    request = payload
    if "message" in payload:
        request = {**payload, "message": _message_for_reader(payload["message"])}
    messages = _telegram().parse_telegram_webhook(request, channel_id)
    return [
        message.model_copy(
            update={
                "raw_payload": deepcopy(payload),
                "metadata": _metadata(payload["message"], message.metadata),
            }
        )
        for message in messages
    ]
