"""An agent's answer that a steering ``Cancel`` ended, as a voice reads it
(RFC §12.2 step 13s)."""

from __future__ import annotations

from typing import Any

from roomkit.models.enums import ChannelType, EventType
from roomkit.models.event import RoomEvent
from roomkit.models.response_metadata import recorded_turn_end
from roomkit.models.streaming import LoopEndMarker


def ends_cancelled(item: Any) -> bool:
    """Whether *item* of a streamed response says a ``Cancel`` ended its loop:
    the row of its last text, which says so, or the loop's end, which comes
    alone when that row is not handed to the channel."""
    if isinstance(item, LoopEndMarker):
        return item.reason == "cancelled"
    return isinstance(item, RoomEvent) and _is_cancelled_text(item)


def is_cancelled_answer(event: RoomEvent) -> bool:
    """Whether *event* is an agent's text whose turn was cut. A voice handed
    its answers once stored has said nothing of it, and never does."""
    return event.source.channel_type == ChannelType.AI and _is_cancelled_text(event)


def _is_cancelled_text(event: RoomEvent) -> bool:
    """Marked so, or its turn's record naming that end: an ACP agent's does in
    its stop reason (RFC §6.4)."""
    if event.type != EventType.MESSAGE:
        return False
    if event.metadata.get("cancelled") is True:
        return True
    return recorded_turn_end(event.metadata) == "cancelled"
