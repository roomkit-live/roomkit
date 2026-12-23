"""Native Buzz relay exports and the RoomKit huddle announcement parser."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from roomkit._lazy import lazy_exports
from roomkit.models.delivery import InboundMessage
from roomkit.models.event import TextContent
from roomkit.providers._url_refusal import (
    masked_url_refusal,
    without_refused_url_pieces,
    without_urls_user_information,
)
from roomkit.providers.utils import exception_text

if TYPE_CHECKING:
    from roomkit_providers.buzz.relay import (
        BuzzRelay,
    )
    from roomkit_providers.buzz.relay import (
        default_message_parser as default_message_parser,
    )
    from roomkit_providers.buzz.relay import (
        parse_buzz_event as parse_buzz_event,
    )
    from roomkit_providers.buzz.relay import (
        parse_buzz_reaction as parse_buzz_reaction,
    )

    BuzzRelaySource = BuzzRelay
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "BuzzRelaySource": "roomkit_providers.buzz.relay:BuzzRelay",
            "default_message_parser": "roomkit_providers.buzz.relay",
            "parse_buzz_event": "roomkit_providers.buzz.relay",
            "parse_buzz_reaction": "roomkit_providers.buzz.relay",
        },
    )

BuzzMessageParser = Callable[[dict[str, Any], str | None], InboundMessage | None]
BuzzOwnerCommandCallback = Callable[[str, dict[str, Any]], Awaitable[None] | None]

KIND_STREAM_MESSAGE = 9
KIND_REACTION = 7
KIND_DELETION = 5
#: Nostr kind for Buzz huddle announcements ("a huddle just started here").
KIND_HUDDLE_STARTED = 48100


def huddle_announcement_parser(
    channel_id: str, *, started_after: int | None = None
) -> BuzzMessageParser:
    """Parser for huddle announcements (kind 48100).

    Emits one :class:`InboundMessage` per announcement with the ephemeral
    huddle id in ``metadata["ephemeral_channel_id"]``. Subscribe the source
    with ``kinds=[KIND_HUDDLE_STARTED]``.

    ``started_after`` (unix seconds) drops announcements replayed from relay
    history — the subscription replays recent events before EOSE, and a
    restarted agent must not chase long-dead huddles.
    """

    def parser(event: dict[str, Any], own_pubkey: str | None) -> InboundMessage | None:
        if event.get("kind") != KIND_HUDDLE_STARTED:
            return None
        if started_after is not None and int(event.get("created_at") or 0) < started_after:
            return None
        try:
            huddle_id = json.loads(event.get("content") or "{}")["ephemeral_channel_id"]
        except (json.JSONDecodeError, KeyError, TypeError):
            return None
        event_id = str(event.get("id", ""))
        return InboundMessage(
            channel_id=channel_id,
            sender_id=str(event.get("pubkey", "")),
            content=TextContent(body=f"huddle started: {huddle_id}"),
            external_id=event_id,
            idempotency_key=event_id,
            metadata={"ephemeral_channel_id": str(huddle_id)},
        )

    return parser


# The provider's cross-package tests use this reference to verify URL redaction.
def _failure_text(exc: Exception) -> str:
    """The words of a failure, the user information of a URL left out:
    websockets repeats a proxy or a relay URL it refuses
    (:func:`masked_url_refusal`), and a redirect it will not follow, as
    written, a password among the rest, and urllib names part of a relay URL
    or a proxy it cannot read; the source's error is logged, and a host may
    show it."""
    text = exception_text(masked_url_refusal(exc) or exc)
    return without_urls_user_information(without_refused_url_pieces(text))
