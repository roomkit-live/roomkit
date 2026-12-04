"""One Anam session's audio sender: its sends go out one at a time, in order.

The SDK stamps each chunk of a turn with a sequence number before its send
and counts the chunk once the send has ended, and the end of a turn resets
the count once sent. Sends that run side by side, one task each, read the
same number while the websocket holds them back: every send here waits for
the one before it to end.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable, Coroutine
from typing import Any

from roomkit.core.task_utils import cancel_and_wait

logger = logging.getLogger("roomkit.providers.anam.avatar")

Send = Callable[[Any], Coroutine[Any, Any, Any]]
"""A send on the session's audio input, given that input."""


class AudioSender:
    """The sender of one session's audio input, started with the session.

    :meth:`feed` takes a send from any thread; it runs on the loop the
    sender was made on, after every send fed before it. Once :meth:`stop`
    is called nothing more is sent: what is queued, and what is fed after,
    is dropped, so a send fed for this session never reaches the next one.
    """

    def __init__(self, stream: Any) -> None:
        self._loop = asyncio.get_running_loop()
        self._sends: asyncio.Queue[Send] = asyncio.Queue()
        self._stopped = False
        self._task = self._loop.create_task(self._run(stream), name="anam_avatar_audio")

    def feed(self, send: Send) -> None:
        """Queue *send*, from the loop or another thread, whose hand-off
        goes to the loop. The send is built there, so a loop closed
        meanwhile leaves nothing unawaited."""
        try:
            on_loop = asyncio.get_running_loop() is self._loop
        except RuntimeError:
            on_loop = False
        if on_loop:
            self._sends.put_nowait(send)
            return
        with contextlib.suppress(RuntimeError):  # the loop has closed
            self._loop.call_soon_threadsafe(self._sends.put_nowait, send)

    def stop(self) -> None:
        """Drop what is queued, and take nothing more."""
        self._stopped = True

    async def close(self) -> None:
        """Stop, and end the send under way."""
        self.stop()
        await cancel_and_wait(self._task)

    async def _run(self, stream: Any) -> None:
        while True:
            send = await self._sends.get()
            if self._stopped:
                return
            try:
                await send(stream)
            except Exception as exc:
                # By its class alone, as a failed close: the SDK's words may
                # carry the key. The sends after it still go out.
                logger.warning("Anam avatar: a send failed (%s)", type(exc).__name__)
