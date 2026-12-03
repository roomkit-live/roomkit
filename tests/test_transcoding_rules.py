"""The default transcoding rules (RFC §6.6)."""

from __future__ import annotations

import pytest

from roomkit import RoomKit
from roomkit._media import media_label, text_form
from roomkit.channels import SMSChannel, TelegramChannel, WhatsAppPersonalChannel
from roomkit.channels.base import Channel
from roomkit.core.event_router import EventRouter, _cut_content
from roomkit.core.transcoder import DefaultContentTranscoder
from roomkit.models.channel import ChannelBinding, ChannelCapabilities
from roomkit.models.context import RoomContext
from roomkit.models.delivery import InboundMessage
from roomkit.models.enums import ChannelMediaType, ChannelType
from roomkit.models.event import (
    AudioContent,
    CompositeContent,
    EditContent,
    EventContent,
    EventSource,
    LocationContent,
    MediaContent,
    RichContent,
    RoomEvent,
    SystemContent,
    TextContent,
    VideoContent,
)
from roomkit.models.room import Room
from roomkit.providers.sms.mock import MockSMSProvider
from roomkit.providers.telegram.mock import MockTelegramProvider
from roomkit.providers.whatsapp.mock import MockWhatsAppProvider
from tests.test_framework import SimpleChannel

_TEXT_AND_SYSTEM = [
    TextContent(body=""),
    SystemContent(body="", code="room_notice", data={"by": "ops"}),
]


@pytest.mark.parametrize("blank", _TEXT_AND_SYSTEM, ids=["text", "system"])
class TestMaxLength:
    """RFC §6.6: a text and a system notice's body are cut alike, every
    other field of the content kept."""

    @staticmethod
    def _cut(blank: TextContent | SystemContent, body: str, max_length: int) -> str:
        cut = _cut_content(blank.model_copy(update={"body": body}), max_length)
        assert isinstance(cut, type(blank))
        assert cut.model_copy(update={"body": ""}) == blank
        return cut.body

    def test_a_cut_body_ends_with_the_marker_within_the_limit(
        self, blank: TextContent | SystemContent
    ) -> None:
        assert self._cut(blank, "élèves présents", 6) == "élè..."

    def test_a_limit_below_four_cuts_without_the_marker(
        self, blank: TextContent | SystemContent
    ) -> None:
        assert self._cut(blank, "élève!", 3) == "élè"

    def test_a_body_within_the_limit_is_the_same_object(
        self, blank: TextContent | SystemContent
    ) -> None:
        short = blank.model_copy(update={"body": "short"})
        assert _cut_content(short, 10) is short

    def test_a_composite_s_part_is_cut_alike(self, blank: TextContent | SystemContent) -> None:
        photo = MediaContent(url="https://example.com/a.jpg", mime_type="image/jpeg")
        part = blank.model_copy(update={"body": "Receipt attached"})
        cut = _cut_content(CompositeContent(parts=[part, photo]), 7)
        assert isinstance(cut, CompositeContent)
        assert cut.parts == [blank.model_copy(update={"body": "Rece..."}), photo]


def _text_only(channel_id: str) -> ChannelBinding:
    return ChannelBinding(
        channel_id=channel_id,
        room_id="r1",
        channel_type=ChannelType.SMS,
        capabilities=ChannelCapabilities(media_types=[ChannelMediaType.TEXT]),
    )


class TestLocation:
    @pytest.mark.parametrize(
        ("latitude", "longitude", "text"),
        [
            (45.5, -73.6, "[Location: (45.5, -73.6)]"),
            (45, -73.0, "[Location: (45.0, -73.0)]"),
            (5e-05, -1.5e-07, "[Location: (0.00005, -0.00000015)]"),
        ],
        ids=["decimals", "whole-degrees", "tiny"],
    )
    async def test_a_location_without_a_name_reads_its_coordinates(
        self, latitude: float, longitude: float, text: str
    ) -> None:
        """Each coordinate with one decimal at least, the shortest that reads
        back as the same number, never an exponent, wherever it is read as
        text (RFC §6.6)."""
        location = LocationContent(latitude=latitude, longitude=longitude)

        transcoded = await DefaultContentTranscoder().transcode(
            location, _text_only("a"), _text_only("b")
        )

        assert transcoded == TextContent(body=text)
        assert text_form(location) == text

    async def test_a_named_location_reads_its_name_first(self) -> None:
        transcoded = await DefaultContentTranscoder().transcode(
            LocationContent(latitude=45.5, longitude=-73.6, label="Office"),
            _text_only("a"),
            _text_only("b"),
        )
        assert transcoded == TextContent(body="[Location: Office (45.5, -73.6)]")


class _PhotoPhone(SimpleChannel):
    """A transport that takes JPEG files of 1000 bytes at most."""

    def capabilities(self) -> ChannelCapabilities:
        return ChannelCapabilities(
            media_types=[ChannelMediaType.TEXT, ChannelMediaType.MEDIA],
            supported_media_types=["image/jpeg"],
            max_media_size_bytes=1000,
        )


async def _delivered(target: Channel, content: EventContent) -> EventContent:
    """What *target* receives when another channel of its room sends *content*."""
    kit = RoomKit()
    kit.register_channel(SimpleChannel("in"))
    kit.register_channel(target)
    await kit.create_room(room_id="r1")
    await kit.attach_channel("r1", "in")
    key = target.recipient_key
    await kit.attach_channel(
        "r1", target.channel_id, metadata={key: "+15550000001"} if key else {}
    )
    await kit.process_inbound(
        InboundMessage(channel_id="in", sender_id="u1", content=content), room_id="r1"
    )
    await kit.close()
    delivered = getattr(target, "delivered", None)
    if delivered is None:
        delivered = [sent["event"] for sent in target._provider.sent]  # noqa: SLF001
    assert len(delivered) == 1
    return delivered[0].content


_JPEG = "https://example.com/a.jpg"


class TestAFileTheTargetDoesNotTake:
    """RFC §5.8, §6.6: a file whose type a non-empty ``supported_media_types``
    does not list, or whose known size is over ``max_media_size_bytes``, is
    delivered as its text form, never dropped nor sent as is; an unknown
    size passes."""

    @pytest.mark.parametrize(
        ("media", "taken"),
        [
            (MediaContent(url=_JPEG, mime_type="image/jpeg"), True),
            (MediaContent(url=_JPEG, mime_type="image/jpeg", size_bytes=1000), True),
            (MediaContent(url=_JPEG, mime_type="image/jpeg", size_bytes=1001), False),
            (
                MediaContent(url="https://example.com/r.pdf", mime_type="application/pdf"),
                False,
            ),
        ],
        ids=["unknown-size", "at-the-limit", "over-the-limit", "unlisted-type"],
    )
    async def test_a_file_is_delivered_only_when_the_target_takes_it(
        self, media: MediaContent, taken: bool
    ) -> None:
        delivered = await _delivered(_PhotoPhone("out"), media)

        assert delivered == (media if taken else TextContent(body=media_label(media)))

    async def test_a_composites_untaken_file_becomes_its_text_and_no_part_is_dropped(
        self,
    ) -> None:
        receipt = MediaContent(
            url="https://example.com/r.pdf", mime_type="application/pdf", filename="r.pdf"
        )
        composite = CompositeContent(parts=[TextContent(body="Your receipt"), receipt])

        delivered = await _delivered(_PhotoPhone("out"), composite)

        assert delivered == TextContent(body="Your receipt\n[Media: r.pdf]")


class TestTheDeclarationsChannelsShip:
    """RFC Appendix A: what a channel lists decides what it is sent."""

    async def test_sms_takes_the_images_appendix_a_lists(self) -> None:
        pdf = MediaContent(url="https://example.com/r.pdf", mime_type="application/pdf")
        photo = MediaContent(url=_JPEG, mime_type="image/jpeg")

        assert await _delivered(SMSChannel("out", provider=MockSMSProvider()), pdf) == (
            TextContent(body=media_label(pdf))
        )
        assert await _delivered(SMSChannel("out", provider=MockSMSProvider()), photo) == photo

    async def test_whatsapp_personal_takes_a_document(self) -> None:
        pdf = MediaContent(url="https://example.com/r.pdf", mime_type="application/pdf")
        channel = WhatsAppPersonalChannel("out", provider=MockWhatsAppProvider())

        assert await _delivered(channel, pdf) == pdf

    @pytest.mark.parametrize(
        "content",
        [
            AudioContent(url="https://example.com/a.ogg"),
            VideoContent(url="https://example.com/v.mp4"),
        ],
        ids=["audio", "video"],
    )
    async def test_telegram_takes_audio_and_video(self, content: EventContent) -> None:
        channel = TelegramChannel("out", provider=MockTelegramProvider())

        assert await _delivered(channel, content) == content


class _EditingPhone(_PhotoPhone):
    """A JPEG-only transport that edits natively."""

    def capabilities(self) -> ChannelCapabilities:
        return super().capabilities().model_copy(update={"supports_edit": True})


@pytest.mark.parametrize(
    ("new_content", "delivered"),
    [
        (
            MediaContent(url="https://example.com/r.pdf", mime_type="application/pdf"),
            TextContent(body="[Media: https://example.com/r.pdf]"),
        ),
        (
            CompositeContent(
                parts=[
                    TextContent(body="Fixed"),
                    MediaContent(url="https://example.com/r.pdf", mime_type="application/pdf"),
                ]
            ),
            TextContent(body="Fixed\n[Media: https://example.com/r.pdf]"),
        ),
        (MediaContent(url=_JPEG, mime_type="image/jpeg"), None),
    ],
    ids=["unlisted-file", "composite-with-an-unlisted-file", "taken-file"],
)
async def test_a_native_edit_carries_its_file_as_the_target_takes_it(
    new_content: EventContent, delivered: EventContent | None
) -> None:
    """RFC §5.8, §6.6: an edit delivered natively to a channel that edits
    carries its new content's files as the channel takes them: a file it
    does not take is its text form, never sent as is."""
    source, target = SimpleChannel("in"), _EditingPhone("out")
    bindings = [
        ChannelBinding(
            channel_id=channel.channel_id,
            room_id="r1",
            channel_type=ChannelType.SMS,
            capabilities=channel.capabilities(),
        )
        for channel in (source, target)
    ]
    edit = EditContent(target_event_id="e1", new_content=new_content)
    event = RoomEvent(
        room_id="r1",
        source=EventSource(channel_id="in", channel_type=ChannelType.SMS),
        content=edit,
    )
    router = EventRouter(channels={"in": source, "out": target})

    await router.broadcast(event, bindings[0], RoomContext(room=Room(id="r1"), bindings=bindings))

    [sent] = target.delivered
    expected = edit if delivered is None else edit.model_copy(update={"new_content": delivered})
    assert sent.content == expected


class _NoMedia(DefaultContentTranscoder):
    """An integrator's transcoder that cannot carry a file at all."""

    async def transcode(
        self,
        content: EventContent,
        source_binding: ChannelBinding,
        target_binding: ChannelBinding,
    ) -> EventContent | None:
        if isinstance(content, MediaContent):
            return None
        return await super().transcode(content, source_binding, target_binding)


_PHOTO = MediaContent(url=_JPEG, mime_type="image/jpeg")


@pytest.mark.parametrize(
    ("transcoder", "new_content", "text"),
    [
        (DefaultContentTranscoder(), TextContent(body="Fixed"), "Correction: Fixed"),
        (DefaultContentTranscoder(), _PHOTO, f"Correction: [Media: {_JPEG}]"),
        (
            DefaultContentTranscoder(),
            CompositeContent(parts=[TextContent(body="Fixed"), _PHOTO]),
            f"Correction: Fixed\n[Media: {_JPEG}]",
        ),
        (
            DefaultContentTranscoder(),
            RichContent(body="<b>Fixed</b>", plain_text="Fixed"),
            "Correction: Fixed",
        ),
        (_NoMedia(), _PHOTO, f"Correction: [Media: {_JPEG}]"),
    ],
    ids=["text", "file-the-target-takes", "composite-with-a-file", "rich", "uncarried-file"],
)
async def test_an_edit_to_a_channel_that_does_not_edit_is_its_text_form(
    transcoder: DefaultContentTranscoder, new_content: EventContent, text: str
) -> None:
    """RFC §6.6: a channel without edit support receives one text, the
    edit's text form, whatever its new content and whatever the channel
    takes of it: never the new content alone, which would read as a new
    message rather than a correction."""
    target = ChannelBinding(
        channel_id="out",
        room_id="r1",
        channel_type=ChannelType.SMS,
        capabilities=ChannelCapabilities(
            media_types=[ChannelMediaType.TEXT, ChannelMediaType.MEDIA, ChannelMediaType.RICH]
        ),
    )
    edit = EditContent(target_event_id="e1", new_content=new_content)

    transcoded = await transcoder.transcode(edit, _text_only("in"), target)

    assert transcoded == TextContent(body=text)
    assert text_form(edit) == text
