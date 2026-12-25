"""Native Buzz relay exports and the RoomKit huddle announcement parser."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.models.delivery import InboundMessage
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
    from roomkit_providers.voice import KIND_HUDDLE_STARTED as KIND_HUDDLE_STARTED
    from roomkit_providers.voice import huddle_announcement_parser as huddle_announcement_parser

    BuzzRelaySource = BuzzRelay
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "KIND_HUDDLE_STARTED": "roomkit.sources._huddle",
            "huddle_announcement_parser": "roomkit.sources._huddle",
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


_deprecate_provider_exports(
    globals(),
    {
        "huddle_announcement_parser": "roomkit_providers.voice.huddle_announcement_parser",
        "KIND_HUDDLE_STARTED": "roomkit_providers.voice.KIND_HUDDLE_STARTED",
    },
)
