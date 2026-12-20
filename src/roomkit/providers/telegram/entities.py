"""Telegram entity offsets and bot mentions."""

from __future__ import annotations

from typing import Any

from roomkit.providers.telegram.api import _telegram


def entity_text(text: str, entity: dict[str, Any]) -> str:
    """Return the stretch of ``text`` an entity covers.

    Telegram's ``offset`` and ``length`` count UTF-16 code units; Python indexes
    strings by code point. The two agree until a character outside the Basic
    Multilingual Plane — an emoji, some scripts, a musical symbol — appears
    earlier in the message, at which point every offset after it is off by one
    per such character. Encoding to UTF-16-LE puts the slice on the same basis
    Telegram measured it in.

    Args:
        text: The message text (or caption) the entity indexes into.
        entity: A Telegram ``MessageEntity``, read for ``offset`` and ``length``.

    Returns:
        The substring the entity covers, empty when the entity points outside
        the text.
    """
    return _telegram().entity_text(text, entity)


def mentions_bot(
    msg: dict[str, Any],
    *,
    bot_username: str | None = None,
    bot_id: int | None = None,
) -> bool:
    """Say whether a message addresses the bot. The fact, not the policy.

    True on any of five things, which are the five ways Telegram lets someone
    reach a bot in a room full of people:

    1. A reply to a message the bot itself sent.
    2. An unqualified ``bot_command`` entity, or one whose ``@username`` suffix
       names this bot. Administrators and bots without privacy mode can receive
       commands addressed to other bots, so delivery alone is not attribution.
    3. A ``mention`` entity whose text is ``@bot_username``.
    4. A ``text_mention`` entity naming the bot's user id — how a mention of an
       account with no username is carried.
    5. ``@bot_username`` present as plain text with no entity at all, which is
       what some clients post.

    Whether to *answer* is not decided here. A group that only responds when
    addressed asks this; a group that responds to everything never needs to.

    Args:
        msg: A Telegram ``message`` object.
        bot_username: The bot's username, without the ``@``. Without it, cases
            3 and 5 cannot be checked.
        bot_id: The bot's numeric user id. Without it, cases 1 and 4 cannot be
            checked.

    Returns:
        True if the message addresses the bot. False when neither identifier
        was supplied — nothing can be attributed to a bot that has not said
        who it is.
    """
    return _telegram().mentions_bot(msg, bot_username=bot_username, bot_id=bot_id)
