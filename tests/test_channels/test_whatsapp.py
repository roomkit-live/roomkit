"""Tests for WhatsApp channel."""

from __future__ import annotations

from roomkit import RoomKit
from roomkit.channels import WebSocketChannel, WhatsAppChannel
from roomkit.models.channel import ChannelBinding
from roomkit.models.context import RoomContext
from roomkit.models.delivery import InboundMessage
from roomkit.models.enums import ChannelMediaType, ChannelType, EventType
from roomkit.models.event import (
    EditContent,
    MediaContent,
    RichContent,
    TemplateContent,
    TextContent,
)
from roomkit.models.room import Room
from roomkit.providers.whatsapp.mock import MockWhatsAppProvider
from tests.conference.test_conference_realtime import until
from tests.conftest import make_event


class TestWhatsAppChannel:
    async def test_handle_inbound(self) -> None:
        ch = WhatsAppChannel("wa1")
        ctx = RoomContext(room=Room(id="r1"))
        msg = InboundMessage(
            channel_id="wa1",
            sender_id="+15551234567",
            content=TextContent(body="hello"),
        )
        event = await ch.handle_inbound(msg, ctx)
        assert event.source.channel_type == ChannelType.WHATSAPP

    async def test_deliver_with_provider(self) -> None:
        provider = MockWhatsAppProvider()
        ch = WhatsAppChannel("wa1", provider=provider)
        binding = ChannelBinding(
            channel_id="wa1",
            room_id="r1",
            channel_type=ChannelType.WHATSAPP,
            metadata={"phone_number": "+15559999999"},
        )
        ctx = RoomContext(room=Room(id="r1"))
        event = make_event(channel_id="wa1", channel_type=ChannelType.WHATSAPP)
        await ch.deliver(event, binding, ctx)
        assert len(provider.sent) == 1

    async def test_capabilities(self) -> None:
        ch = WhatsAppChannel("wa1")
        caps = ch.capabilities()
        assert ChannelMediaType.TEMPLATE in caps.media_types
        assert caps.supports_templates is True


class TestWhatsAppMaxLength:
    async def test_a_rich_text_a_caption_and_an_edit_reach_the_provider_cut(self) -> None:
        """RFC §6.6, through the public API: a rich text's body and plain
        text and an edit's text form reach the provider cut to the
        channel's max_length (4096 code points, the last three the marker),
        an image's caption to its caption_max_length (1024), every other
        field kept; a template, which the vendor validates, reaches it
        whole."""
        provider = MockWhatsAppProvider()
        kit = RoomKit()
        kit.register_channel(WhatsAppChannel("wa", provider=provider))
        kit.register_channel(WebSocketChannel("bank"))
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "bank")
        await kit.attach_channel("r1", "wa", metadata={"phone_number": "+15550000001"})
        long = "\N{GRINNING FACE}" * 30_000
        cut = "\N{GRINNING FACE}" * 4093 + "..."
        rich = RichContent(
            body=long,
            plain_text=long,
            buttons=[{"text": "Pay", "id": "pay"}],
            quick_replies=["Later"],
        )
        photo = MediaContent(url="https://example.com/a.jpg", mime_type="image/jpeg", caption=long)
        template = TemplateContent(template_id="order_ready", parameters={"1": long}, body=long)

        first = await kit.send_event("r1", "bank", TextContent(body="Hello"), participant_id="u1")
        edit = EditContent(target_event_id=first.id, new_content=TextContent(body=long))
        await kit.send_event("r1", "bank", edit, event_type=EventType.EDIT, participant_id="u1")
        for content in (rich, photo, template):
            await kit.send_event("r1", "bank", content)
        await until(lambda: len(provider.sent) == 5)

        sent = [record["event"].content for record in provider.sent]
        # The channel edits nothing: the edit is its text form (RMK-2382).
        assert sent[1] == TextContent(body=("Correction: " + long)[:4093] + "...")
        assert sent[2] == rich.model_copy(update={"body": cut, "plain_text": cut})
        # A caption to the platform's caption limit, 1024 (RMK-2383).
        assert sent[3] == photo.model_copy(update={"caption": "\N{GRINNING FACE}" * 1021 + "..."})
        assert sent[4] == template
        await kit.close()
