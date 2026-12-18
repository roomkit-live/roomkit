"""iMessage chat routing and provider delivery (RFC Appendix A.19)."""

from __future__ import annotations

import pytest

from roomkit import (
    ChannelCategory,
    ChannelType,
    IMessageChannel,
    InboundMessage,
    RoomKit,
    TextContent,
)
from roomkit.models.enums import ChannelDirection, ChannelMediaType
from roomkit.providers.imessage import MockIMessageProvider


def message(chat: str, key: str) -> InboundMessage:
    return InboundMessage(
        channel_id="line",
        sender_id="user@example.com",
        metadata={"chat_id": chat},
        idempotency_key=key,
        content=TextContent(body="Hello"),
    )


async def test_chat_routing_and_delivery() -> None:
    kit = RoomKit()
    mock = MockIMessageProvider()
    channel = IMessageChannel("line", provider=mock)
    assert channel.channel_type == ChannelType.IMESSAGE
    assert channel.category == ChannelCategory.TRANSPORT
    assert channel.direction == ChannelDirection.BIDIRECTIONAL
    assert channel.capabilities().media_types == [ChannelMediaType.TEXT]
    kit.register_channel(channel)
    try:
        first = await kit.process_inbound(message("chat-1", "event-1"))
        again = await kit.process_inbound(message("chat-1", "event-2"))
        other = await kit.process_inbound(message("chat-2", "event-3"))
        duplicate = await kit.process_inbound(message("chat-1", "event-1"))
        assert first.event and again.event and other.event
        assert duplicate.duplicate
        room = first.event.room_id
        assert room == again.event.room_id != other.event.room_id
        assert first.event.source.participant_id == "user@example.com"
        binding = await kit.store.get_binding(room, "line")
        assert binding and binding.metadata["imessage_chat_id"] == "chat-1"
        await kit.post(room, "Answer")
    finally:
        await kit.close()
    assert [m["to"] for m in mock.sent] == ["chat-1"]
    assert mock.sent[0]["event"].content == TextContent(body="Answer")


def test_a_missing_chat_never_selects_the_author() -> None:
    channel = IMessageChannel("line")
    assert channel.reply_metadata(message("", "event-1")) == {}
    with pytest.raises(NotImplementedError):
        MockIMessageProvider().verify_signature(b"{}", "bad")
