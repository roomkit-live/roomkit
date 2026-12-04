"""Tests for HTTP webhook channel."""

from __future__ import annotations

import pytest

from roomkit.channels import HTTPChannel
from roomkit.models.channel import ChannelBinding
from roomkit.models.context import RoomContext
from roomkit.models.delivery import InboundMessage
from roomkit.models.enums import ChannelMediaType, ChannelType
from roomkit.models.event import TextContent
from roomkit.models.room import Room
from roomkit.providers.http.mock import MockHTTPProvider
from tests.conftest import make_event


class TestHTTPChannel:
    async def test_handle_inbound(self) -> None:
        ch = HTTPChannel("http1")
        ctx = RoomContext(room=Room(id="r1"))
        msg = InboundMessage(
            channel_id="http1",
            sender_id="user1",
            content=TextContent(body="hello"),
        )
        event = await ch.handle_inbound(msg, ctx)
        assert event.room_id == "r1"
        assert event.source.channel_type == ChannelType.WEBHOOK

    @pytest.mark.parametrize(
        ("held", "to"), [("user-456", "user-456"), (42, "42")], ids=["string", "integer"]
    )
    async def test_deliver_with_provider(self, held: str | int, to: str) -> None:
        """The provider is handed the recipient as text, an integer as its
        digits, as ``send(event, to: str)`` says (RFC §5.7)."""
        provider = MockHTTPProvider()
        ch = HTTPChannel("http1", provider=provider)
        binding = ChannelBinding(
            channel_id="http1",
            room_id="r1",
            channel_type=ChannelType.WEBHOOK,
            metadata={"recipient_id": held},
        )
        ctx = RoomContext(room=Room(id="r1"))
        event = make_event(channel_id="http1", channel_type=ChannelType.WEBHOOK)
        await ch.deliver(event, binding, ctx)
        assert [sent["to"] for sent in provider.sent] == [to]

    async def test_capabilities(self) -> None:
        ch = HTTPChannel("http1")
        caps = ch.capabilities()
        assert ChannelMediaType.TEXT in caps.media_types
        assert ChannelMediaType.RICH in caps.media_types
