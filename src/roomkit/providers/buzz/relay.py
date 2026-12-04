"""Buzz relay provider backed by a shared BuzzClient source.

Outbound sends go over the HTTP bridge (``buzzkit.BuzzClient.send_message``),
reusing the connection and identity owned by the paired
:class:`~roomkit.sources.buzz.BuzzRelaySource`. This module never imports
``buzzkit`` at load time — the client is owned by the source.
"""

from __future__ import annotations

import logging
import string
from typing import TYPE_CHECKING, Any

from roomkit.models.delivery import ProviderResult
from roomkit.models.event import RoomEvent
from roomkit.providers._url_refusal import (
    without_refused_url_pieces,
    without_urls_user_information,
)
from roomkit.providers.buzz.base import BuzzRelayProvider
from roomkit.providers.http_errors import final_refusal
from roomkit.providers.utils import exception_text, extract_event_text

if TYPE_CHECKING:
    from roomkit.sources.buzz import BuzzRelaySource

logger = logging.getLogger("roomkit.providers.buzz")


class BuzzProvider(BuzzRelayProvider):
    """Outbound Buzz delivery via a shared :class:`BuzzRelaySource` client.

    The provider delegates every send to the ``buzzkit.BuzzClient`` owned by the
    paired source. It does **not** manage the connection lifecycle — that stays
    with the source. Sends use the HTTP bridge, so they succeed even when the
    inbound WebSocket is mid-reconnect.
    """

    def __init__(self, source: BuzzRelaySource) -> None:
        self._source = source

    @property
    def name(self) -> str:
        return "buzz"

    async def send(self, event: RoomEvent, to: str) -> ProviderResult:
        """Post ``event`` to Buzz channel ``to`` (a relay channel UUID).

        ``channel_data.thread_id`` (the thread-root Nostr event id, as set by
        the inbound parser) threads the message as a NIP-10 reply — the same
        provider-native contract Discord and Teams use. A ``thread_id`` that
        is not an event id (64 hex digits) names no message to reply to: the
        message is sent on its own, as Discord's provider does.

        A send the relay does not accept fails with the relay's reason, or
        ``not_accepted`` when it gives none; a failed request fails with the
        error's words, or its type's name when it has none.
        """
        client: Any = self._source.client
        if client is None:
            return ProviderResult(success=False, error="buzz_not_ready")
        text = extract_event_text(event)
        if not text:
            return final_refusal("empty_message", result_cls=ProviderResult)
        thread_id = _reply_root(event)
        try:
            if thread_id:
                result = await client.send_message(to, text, reply_to=thread_id)
            else:
                result = await client.send_message(to, text)
        except Exception as exc:
            error = _failure_text(exc)
            logger.warning("Buzz send failed: %s", error)
            return ProviderResult(success=False, error=error)
        return _answered(result)

    async def send_reaction(self, target_event_id: str, emoji: str) -> ProviderResult:
        """React to a relay event (kind 7) through the shared client."""
        client: Any = self._source.client
        if client is None:
            return ProviderResult(success=False, error="buzz_not_ready")
        try:
            result = await client.react(target_event_id, emoji)
        except Exception as exc:
            error = _failure_text(exc)
            logger.warning("Buzz reaction failed: %s", error)
            return ProviderResult(success=False, error=error)
        return _answered(result)

    async def remove_reaction(self, reaction_event_id: str) -> ProviderResult:
        """Retract our own reaction (kind 5) through the shared client."""
        client: Any = self._source.client
        if client is None:
            return ProviderResult(success=False, error="buzz_not_ready")
        try:
            result = await client.remove_reaction(reaction_event_id)
        except Exception as exc:
            error = _failure_text(exc)
            logger.warning("Buzz reaction removal failed: %s", error)
            return ProviderResult(success=False, error=error)
        return _answered(result)


def _failure_text(exc: Exception) -> str:
    """The words of a failed post, nothing of a URL's credentials in them:
    buzzkit builds an httpx client for each post, and httpx repeats a piece
    of a proxy (or of the relay URL) it cannot read, and the user information
    of one whose scheme it refuses. The error is logged, and a host may show
    it."""
    return without_urls_user_information(without_refused_url_pieces(exception_text(exc)))


def _reply_root(event: RoomEvent) -> str | None:
    """The event id ``channel_data.thread_id`` names, if it is one: 64 hex
    digits, in either case (buzzkit writes it in lowercase)."""
    thread_id = event.channel_data.thread_id if event.channel_data else None
    if thread_id and len(thread_id) == 64 and all(c in string.hexdigits for c in thread_id):
        return thread_id
    return None


def _answered(answer: Any) -> ProviderResult:
    """The relay's answer to a posted event as a result: an event it did not
    accept fails with its reason, or ``not_accepted`` when it gives none. An
    answer that is no JSON object says no more than one without
    ``accepted``."""
    if not isinstance(answer, dict):
        answer = {}
    event_id = answer.get("event_id")
    if answer.get("accepted", False):
        return ProviderResult(success=True, provider_message_id=event_id)
    reason = str(answer.get("message") or "") or "not_accepted"
    return ProviderResult(success=False, provider_message_id=event_id, error=reason)
