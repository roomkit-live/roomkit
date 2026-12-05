"""The default transcoding rules (RFC §6.6)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from roomkit import RoomKit
from roomkit._media import media_label, text_form
from roomkit.channels import (
    MessengerChannel,
    SMSChannel,
    TeamsChannel,
    TelegramChannel,
    WhatsAppChannel,
    WhatsAppPersonalChannel,
)
from roomkit.channels.base import Channel
from roomkit.core._max_length import cut_content as _cut_content
from roomkit.core.event_router import EventRouter
from roomkit.core.transcoder import DefaultContentTranscoder
from roomkit.models.channel import ChannelBinding, ChannelCapabilities
from roomkit.models.context import RoomContext
from roomkit.models.delivery import InboundMessage
from roomkit.models.enums import ChannelMediaType, ChannelType, DeleteType, EventType
from roomkit.models.event import (
    AudioContent,
    CompositeContent,
    DeleteContent,
    EditContent,
    EventContent,
    EventSource,
    LocationContent,
    MediaContent,
    RichContent,
    RoomEvent,
    SystemContent,
    TemplateContent,
    TextContent,
    VideoContent,
)
from roomkit.models.room import Room
from roomkit.providers.messenger.mock import MockMessengerProvider
from roomkit.providers.sms.mock import MockSMSProvider
from roomkit.providers.teams.mock import MockTeamsProvider
from roomkit.providers.telegram.mock import MockTelegramProvider
from roomkit.providers.whatsapp.mock import MockWhatsAppProvider
from tests.test_framework import SimpleChannel

_RICH = RichContent(
    body="",
    buttons=[{"text": "Pay", "callback_data": "pay"}],
    cards=[{"title": "Invoice"}],
    quick_replies=["Later"],
)
_PHOTO_PART = MediaContent(url="https://example.com/a.jpg", mime_type="image/jpeg")

_CUT_TEXTS = [
    (TextContent(body=""), "body"),
    (SystemContent(body="", code="room_notice", data={"by": "ops"}), "body"),
    (_RICH, "body"),
    (_RICH.model_copy(update={"plain_text": ""}), "plain_text"),
    (_PHOTO_PART.model_copy(update={"filename": "a.jpg", "caption": ""}), "caption"),
]

_WRAPS: dict[str, Callable[[EventContent], EventContent]] = {
    "composite-part": lambda part: CompositeContent(parts=[part, _PHOTO_PART]),
    "native-edit": lambda new: EditContent(target_event_id="e1", new_content=new),
    "native-edit-composite-part": lambda part: EditContent(
        target_event_id="e1", new_content=CompositeContent(parts=[part, _PHOTO_PART])
    ),
}


@pytest.mark.parametrize(
    ("blank", "field"),
    _CUT_TEXTS,
    ids=["text", "system", "rich-body", "rich-plain-text", "media-caption"],
)
class TestMaxLength:
    """RFC §6.6: a text's and a system notice's body, a rich text's body and
    plain text, and a media's caption are cut alike, every other field of
    the content kept, alone, as a composite's part or in a native edit's new
    content."""

    @staticmethod
    def _cut(blank: EventContent, field: str, text: str, max_length: int) -> str:
        cut = _cut_content(blank.model_copy(update={field: text}), max_length)
        assert isinstance(cut, type(blank))
        assert cut.model_copy(update={field: ""}) == blank
        return getattr(cut, field)

    def test_a_cut_text_ends_with_the_marker_within_the_limit(
        self, blank: EventContent, field: str
    ) -> None:
        assert self._cut(blank, field, "élèves présents", 6) == "élè..."

    def test_a_limit_below_four_cuts_without_the_marker(
        self, blank: EventContent, field: str
    ) -> None:
        assert self._cut(blank, field, "élève!", 3) == "élè"

    @pytest.mark.parametrize("wrap", [None, *_WRAPS.values()], ids=["alone", *_WRAPS])
    def test_a_text_within_the_limit_is_the_same_object(
        self,
        blank: EventContent,
        field: str,
        wrap: Callable[[EventContent], EventContent] | None,
    ) -> None:
        short = blank.model_copy(update={field: "short"})
        content = short if wrap is None else wrap(short)
        assert _cut_content(content, 10) is content

    @pytest.mark.parametrize("wrap", _WRAPS.values(), ids=list(_WRAPS))
    def test_a_text_held_inside_is_cut_alike(
        self, blank: EventContent, field: str, wrap: Callable[[EventContent], EventContent]
    ) -> None:
        whole = wrap(blank.model_copy(update={field: "Receipt attached"}))

        assert _cut_content(whole, 7) == wrap(blank.model_copy(update={field: "Rece..."}))


@pytest.mark.parametrize(
    ("rich", "max_length", "body"),
    [
        (
            RichContent(body="Run:\n```bash\npip install roomkit\n```"),
            26,
            "Run:\n```bash\npip instal...",
        ),
        (
            RichContent(
                body='<p>See <a href="https://example.com">pricing</a></p>', format="html"
            ),
            22,
            '<p>See <a href="htt...',
        ),
    ],
    ids=["markdown-fence", "html-tag"],
)
def test_a_rich_body_is_cut_with_no_regard_for_its_markup(
    rich: RichContent, max_length: int, body: str
) -> None:
    """RFC §6.6: a rich body is cut as a text is, wherever the cut falls
    in its markup: inside a fence, inside a tag."""
    assert _cut_content(rich, max_length) == rich.model_copy(update={"body": body})


@pytest.mark.parametrize("wrap", _WRAPS.values(), ids=list(_WRAPS))
def test_a_template_held_inside_is_never_cut(
    wrap: Callable[[EventContent], EventContent],
) -> None:
    """RFC §6.6: a template is checked against the model approved for it,
    which a cut would break; held in a composite or as a native edit's new
    content, it is not cut either (the end-to-end test in
    tests/test_channels/test_whatsapp.py sends one alone)."""
    template = TemplateContent(
        template_id="order_ready", parameters={"1": "x" * 20}, body="y" * 20
    )
    content = wrap(template)

    assert _cut_content(content, 8) is content


_CALLING = _PHOTO_PART.model_copy(update={"caption": "Thank you for calling"})


@pytest.mark.parametrize("wrap", [None, *_WRAPS.values()], ids=["alone", *_WRAPS])
@pytest.mark.parametrize(
    ("max_length", "caption_max_length", "caption"),
    [
        (8, 6, "Tha..."),
        (8, 20, "Thank..."),
        (None, 6, "Tha..."),
        (None, 3, "Tha"),
    ],
    ids=["caption-limit-smaller", "max-length-smaller", "caption-limit-alone", "below-four"],
)
def test_a_caption_is_cut_to_the_smaller_of_its_limit_and_max_length(
    max_length: int | None,
    caption_max_length: int,
    caption: str,
    wrap: Callable[[EventContent], EventContent] | None,
) -> None:
    """RFC §6.6: a platform may take less of a caption than of a text; a
    caption is cut to the smaller of the two limits, as a text is, alone,
    as a composite's part or in a native edit's new content."""
    cut = _CALLING.model_copy(update={"caption": caption})
    content, expected = (_CALLING, cut) if wrap is None else (wrap(_CALLING), wrap(cut))

    assert _cut_content(content, max_length, caption_max_length) == expected


@pytest.mark.parametrize(
    ("blank", "field"), _CUT_TEXTS[:-1], ids=["text", "system", "rich-body", "rich-plain-text"]
)
@pytest.mark.parametrize("wrap", [None, *_WRAPS.values()], ids=["alone", *_WRAPS])
def test_a_caption_limit_leaves_every_other_text_to_max_length(
    blank: EventContent, field: str, wrap: Callable[[EventContent], EventContent] | None
) -> None:
    """RFC §6.6: ``caption_max_length`` cuts a caption only."""
    calling = blank.model_copy(update={field: "Thank you for calling"})
    content = calling if wrap is None else wrap(calling)

    assert _cut_content(content, None, 3) is content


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

    @pytest.mark.parametrize(
        "channel",
        [
            lambda: TelegramChannel("out", provider=MockTelegramProvider()),
            lambda: WhatsAppChannel("out", provider=MockWhatsAppProvider()),
        ],
        ids=["telegram", "whatsapp"],
    )
    async def test_telegram_and_whatsapp_take_a_caption_of_1024_and_a_text_of_4096(
        self, channel: Callable[[], Channel]
    ) -> None:
        """Their platforms refuse a caption over 1024 characters and a text
        over 4096: a caption is cut to 1024, a text to 4096 (RFC §6.6)."""
        grin = "\N{GRINNING FACE}"
        photo = MediaContent(url=_JPEG, mime_type="image/jpeg", caption=grin * 1024)
        longer = photo.model_copy(update={"caption": grin * 1025})
        text = TextContent(body=grin * 4096)

        assert await _delivered(channel(), photo) == photo
        assert await _delivered(channel(), longer) == photo.model_copy(
            update={"caption": grin * 1021 + "..."}
        )
        assert await _delivered(channel(), text) == text

    @pytest.mark.parametrize(
        ("factory", "provider_class"),
        [
            (TelegramChannel, MockTelegramProvider),
            (TeamsChannel, MockTeamsProvider),
            (WhatsAppChannel, MockWhatsAppProvider),
            (WhatsAppPersonalChannel, MockWhatsAppProvider),
            (MessengerChannel, MockMessengerProvider),
        ],
        ids=["telegram", "teams", "whatsapp", "whatsapp-personal", "messenger"],
    )
    async def test_an_edit_and_a_delete_reach_a_platform_as_their_text(
        self, factory: Callable[..., Channel], provider_class: Callable[[], Any]
    ) -> None:
        """A provider that changes no message by the platform's id, as
        these mocks and the Messenger and Twilio WhatsApp providers, makes
        its channel declare neither change: each reaches the platform as
        its text form, a new message (RFC §6.6, Appendix A.3 to A.6, A.13).
        The providers that do are proven in their own tests."""
        provider = provider_class()
        target = factory("out", provider=provider)
        kit = RoomKit()
        kit.register_channel(SimpleChannel("in"))
        kit.register_channel(target)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "in")
        await kit.attach_channel("r1", "out", metadata={target.recipient_key: "+15550000001"})

        first = await kit.send_event("r1", "in", TextContent(body="Hello"), participant_id="u1")
        edit = EditContent(target_event_id=first.id, new_content=TextContent(body="Hi"))
        await kit.send_event("r1", "in", edit, event_type=EventType.EDIT, participant_id="u1")
        delete = DeleteContent(target_event_id=first.id, delete_type=DeleteType.SENDER)
        await kit.send_event("r1", "in", delete, event_type=EventType.DELETE, participant_id="u1")
        await kit.close()

        assert [sent["event"].content for sent in provider.sent] == [
            TextContent(body="Hello"),
            TextContent(body="Correction: Hi"),
            TextContent(body="[Message deleted]"),
        ]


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
