"""When an MCP provider's tool listing is stale, for a tool source (RFC §21.2).

A provider read as a tool source lists its server's tools again at the start
of a turn when the listing it holds is stale:

- a change the server announced since it was taken makes it stale: a
  ``notifications/tools/list_changed``, on a ``subscriptions/listen`` stream
  asking for it (MCP 2026-07-28) or on the connection (an earlier revision);
- on 2026-07-28, a listing whose ``ttlMs`` elapsed is stale. One whose
  ``ttlMs`` is 0 is stale as soon as it is taken, unless the provider listened
  for the server's announcements before taking it and still does: a server
  that announces its changes is listed again on an announcement alone;
- on an earlier revision a listing carries no time: it stays as taken until
  the server announces a change.

The time is a freshness hint the provider reads when it needs the tools, never
a polling interval (MCP 2026-07-28, caching).
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import time
from typing import Any

logger = logging.getLogger("roomkit.tools.mcp")


def listing_ttl_ms(page: dict[str, Any]) -> int:
    """The ``ttlMs`` a listing page carries: 0 when absent, negative or not
    an integer (MCP 2026-07-28, caching)."""
    ttl = page.get("ttlMs")
    if isinstance(ttl, bool) or not isinstance(ttl, int) or ttl < 0:
        return 0
    return ttl


class ListingFreshness:
    """Whether a provider's listing is stale, and the ``subscriptions/listen``
    stream it opens to hear of a change on a 2026-07-28 connection to a server
    that announces them (``tools.listChanged``)."""

    def __init__(self, *, modern: bool, announces: bool, target: str) -> None:
        self._modern = modern
        self._announces = announces
        self._target = target
        self._ttl_ms = 0
        self._listed_at = 0.0
        # Announcements counted as they arrive; the listing held reflects
        # those counted before it was asked for.
        self._announced = 0
        self._seen = 0
        # Whether the stream open now was open when the listing was taken: a
        # stream that ends clears it, so one opened after a gap does not vouch
        # for a listing taken before it.
        self._heard_since_listing = False
        self._listening = False
        # A stream the server refused, or ended itself, is not asked again.
        self._given_up = False
        self._watch: asyncio.Task[None] | None = None

    @property
    def announcements(self) -> int:
        """How many changes the server announced so far: read before a listing
        is asked for, and given to :meth:`listed` once it is taken."""
        return self._announced

    def listed(self, ttl_ms: int, announcements: int) -> None:
        """A listing was taken now, carrying *ttl_ms* (its pages' least), asked
        for after *announcements* announcements: one that arrived while it
        was being read leaves it stale."""
        self._ttl_ms = ttl_ms
        self._listed_at = time.monotonic()
        self._seen = announcements
        self._heard_since_listing = self._listening

    def changed(self) -> None:
        """The server announced a change to its tools."""
        self._announced += 1

    def stale(self) -> bool:
        """Whether the listing held should be taken again before it is read."""
        if self._announced > self._seen:
            return True
        if not self._modern:
            return False
        if self._ttl_ms > 0:
            return time.monotonic() >= self._listed_at + self._ttl_ms / 1000
        return not (self._heard_since_listing and self._listening)

    async def listen(self, session: Any, timeout: float) -> None:
        """Open the stream the server's announcements come on, once, when the
        connection speaks 2026-07-28 and the server announces its changes;
        again after a stream that was lost. Waits *timeout* seconds at most
        for the server to acknowledge it: one that does not is not asked
        again, nor one that refused it or ended it."""
        if not (self._modern and self._announces) or self._given_up:
            return
        if self._watch is not None and not self._watch.done():
            return
        acknowledged: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        # The stream outlives the turn that opens it: it carries none of its
        # context (its loop, its span, the trace a request would carry).
        self._watch = asyncio.create_task(
            self._hear(session, acknowledged), context=contextvars.Context()
        )
        try:
            heard = await asyncio.wait_for(asyncio.shield(acknowledged), timeout)
        except TimeoutError:
            logger.warning(
                "MCP server %s did not acknowledge subscriptions/listen within %s s; "
                "its tool listing is read by its time alone",
                self._target,
                timeout,
            )
            self._given_up = True
            await self.close()
            return
        if not heard:
            self._given_up = True

    async def _hear(self, session: Any, acknowledged: asyncio.Future[bool]) -> None:
        from mcp.client.subscriptions import SubscriptionLost, ToolsListChanged, listen
        from mcp.shared.exceptions import MCPError

        try:
            async with listen(session, tools_list_changed=True) as subscription:
                if not subscription.honored.tools_list_changed:
                    acknowledged.set_result(False)
                    return
                self._listening = True
                acknowledged.set_result(True)
                async for event in subscription:
                    if isinstance(event, ToolsListChanged):
                        self.changed()
            # The server ended the stream itself: it is not asked again.
            self._given_up = True
        except SubscriptionLost:
            # Opened again at the next read, the listing then taken again.
            logger.info("MCP server %s: the tools-list subscription was lost", self._target)
        except MCPError as error:
            logger.warning(
                "MCP server %s refused subscriptions/listen (%s); its tool listing is "
                "read by its time alone",
                self._target,
                error,
            )
            self._given_up = True
        except Exception:
            logger.warning(
                "MCP server %s: the tools-list subscription failed; its tool listing is "
                "read by its time alone",
                self._target,
                exc_info=True,
            )
            self._given_up = True
        finally:
            self._listening = False
            self._heard_since_listing = False
            if not acknowledged.done():
                acknowledged.set_result(False)

    async def close(self) -> None:
        """End the stream, if one is open."""
        watch, self._watch = self._watch, None
        if watch is None:
            return
        watch.cancel()
        try:
            await watch
        except asyncio.CancelledError:
            # The stream's own end; the caller's cancellation goes on.
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise
