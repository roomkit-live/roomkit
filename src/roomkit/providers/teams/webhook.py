"""Read Microsoft Teams activities through roomkit-providers."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from roomkit.models.delivery import InboundMessage
from roomkit.providers.teams.bot_framework import _teams


def parse_teams_activity(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract common fields from a Bot Framework Activity payload.

    Returns a dict with ``activity_type``, ``conversation_id``,
    ``conversation_type``, ``conversation_name``, ``is_group``,
    ``service_url``, ``tenant_id``, ``sender_id``, ``sender_name``,
    ``bot_id``, ``members_added``, and ``members_removed``.  Useful for
    handling lifecycle events (``conversationUpdate``) alongside message
    parsing.
    """
    return _teams().parse_teams_activity(payload)


def is_bot_added(payload: dict[str, Any], bot_id: str | None = None) -> bool:
    """Check if a ``conversationUpdate`` Activity indicates the bot was added.

    Args:
        payload: Raw Bot Framework Activity dict.
        bot_id: The bot's AAD ID.  If *None*, falls back to
            ``payload["recipient"]["id"]`` (the bot in most Activities).

    Returns:
        ``True`` if the Activity is a ``conversationUpdate`` with the bot
        in ``membersAdded``.
    """
    return _teams().is_bot_added(payload, bot_id)


def parse_teams_webhook(
    payload: dict[str, Any],
    channel_id: str,
) -> list[InboundMessage]:
    """Convert a Bot Framework Activity payload into InboundMessages.

    Bot Framework sends one Activity per HTTP POST.  Only ``type="message"``
    activities with non-empty text are converted.  ``<at>BotName</at>``
    mention tags are stripped from group chat messages.

    Check the request's ``Authorization`` token with
    :meth:`BotFrameworkTeamsProvider.verify_signature`, on the body this
    payload was read from, before calling this.
    """
    messages = _teams().parse_teams_webhook(payload, channel_id)
    # The 0.2.0 wheel can round integers in the activity's attachments.
    return [message.model_copy(update={"raw_payload": deepcopy(payload)}) for message in messages]


def parse_teams_reactions(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse reaction events from a ``messageReaction`` Activity.

    Teams sends ``messageReaction`` activities when a user adds or removes
    a reaction (like, heart, laugh, etc.) on a message.  This helper
    normalises both ``reactionsAdded`` and ``reactionsRemoved`` into a flat
    list of dicts.

    Args:
        payload: Raw Bot Framework Activity dict.

    Returns:
        A list of dicts, each with keys ``action`` (``"add"`` or
        ``"remove"``), ``emoji``, ``sender_id``, ``sender_name``, and
        ``target_activity_id``.  Returns an empty list if the Activity
        is not a ``messageReaction`` or has no reactions.
    """
    return _teams().parse_teams_reactions(payload)
