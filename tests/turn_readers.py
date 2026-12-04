"""What a turn's reader was handed, for a test that cuts the turn once it
began (RFC §12.2 step 13s).

A turn begins with the first thing its reader is handed: cut before that, it
names no end and keeps no text. Its provider cannot tell when that is, since
the turn backend reads deltas ahead of the reader (RFC §10.6.4): a test that
cut on the provider's own signal lost the race on a loaded runner (RMK-2467).
Such a test waits on the channel rendering the stream instead or, for a turn
no channel renders, on its reader itself.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest

from roomkit.core.mixins._response_reader import ResponseReader
from roomkit.models.channel import ChannelBinding, ChannelOutput
from roomkit.models.context import RoomContext
from roomkit.models.event import RoomEvent
from tests.test_framework import SimpleChannel


class RendersStreams(SimpleChannel):
    """A transport that renders each answer as it streams."""

    def __init__(self, channel_id: str) -> None:
        super().__init__(channel_id)
        self._reading: dict[str, asyncio.Event] = {}

    def reading(self, channel_id: str) -> asyncio.Event:
        """Set once this transport was handed the first text of an answer of
        *channel_id*, until that answer's stream ends."""
        return self._reading.setdefault(channel_id, asyncio.Event())

    @property
    def supports_streaming_delivery(self) -> bool:
        return True

    async def deliver_stream(
        self,
        text_stream: AsyncIterator[Any],
        event: RoomEvent,
        binding: ChannelBinding,
        context: RoomContext,
    ) -> ChannelOutput:
        reading = self.reading(event.source.channel_id)
        try:
            async for item in text_stream:
                if isinstance(item, str) and item:
                    reading.set()
        finally:
            reading.clear()
        return ChannelOutput.empty()


def first_text_read(monkeypatch: pytest.MonkeyPatch) -> asyncio.Event:
    """Set once a turn's reader was handed its first text, for a turn no
    channel renders: a delegated turn's reader writes its trace and hands
    nothing to any channel, so the reader itself is watched."""
    read = asyncio.Event()
    next_item = ResponseReader.next

    async def watched(self: ResponseReader) -> Any:
        item = await next_item(self)
        if isinstance(item, str) and item:
            read.set()
        return item

    monkeypatch.setattr(ResponseReader, "next", watched)
    return read
