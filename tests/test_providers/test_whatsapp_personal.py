"""Tests for WhatsApp Personal provider."""

from __future__ import annotations

import re
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call, patch

import httpx
import pytest

from roomkit import RoomKit
from roomkit.channels import WebSocketChannel, WhatsAppPersonalChannel
from roomkit.models.channel import RetryPolicy
from roomkit.models.enums import ChannelType, EventType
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
    TextContent,
    ToolCallContent,
    VideoContent,
)
from roomkit.providers.whatsapp.personal import WhatsAppPersonalProvider, _build_jid_str
from roomkit.sources.base import SourceStatus

try:  # neonize loads libmagic, a system library, as it is imported
    import magic  # noqa: F401
except ImportError as _missing:
    _NO_LIBMAGIC: str | None = str(_missing)
else:
    _NO_LIBMAGIC = None
needs_libmagic = pytest.mark.skipif(
    _NO_LIBMAGIC is not None, reason=f"neonize cannot load: {_NO_LIBMAGIC}"
)

# =============================================================================
# Helpers
# =============================================================================

# Five base64 characters: no padding completes them.
_UNDECODABLE = "QUJDM"


def _make_resp() -> MagicMock:
    """Build a mock send response with a string ID."""
    resp = MagicMock()
    resp.ID = "msg-001"
    return resp


def _make_source(*, connected: bool = True) -> MagicMock:
    """Build a mock WhatsAppPersonalSourceProvider."""
    source = MagicMock()
    source.status = SourceStatus.CONNECTED if connected else SourceStatus.STOPPED
    client = AsyncMock()
    resp = _make_resp()
    client.send_message = AsyncMock(return_value=resp)
    client.send_image = AsyncMock(return_value=resp)
    client.send_document = AsyncMock(return_value=resp)
    client.send_audio = AsyncMock(return_value=resp)
    client.send_video = AsyncMock(return_value=resp)
    client.send_location = AsyncMock(return_value=resp)
    # build_audio_message returns a Message-like object with audioMessage.mimetype
    audio_msg = MagicMock()
    audio_msg.audioMessage.mimetype = "audio/ogg"
    client.build_audio_message = AsyncMock(return_value=audio_msg)
    source.client = client
    return source


_JID = "1234567890@s.whatsapp.net"
_PNG = "https://cdn.example.com/a.png"

# What a neonize send raises, and the error a send writes of it: a failure in
# its own words, or by its class where it has none, as neonize raises httpx's
# ReadError of a media link whose server reset the connection (RMK-2509).
_FAILURES = {
    "worded": (lambda: Exception("network error"), "network error"),
    "reset": (lambda: httpx.ReadError(""), "ReadError"),
}
_PICTURE = MediaContent(url=_PNG, mime_type="image/png")
_REFERENCE = MediaContent(url="app-media://photo-42", mime_type="image/jpeg")


def _make_event(content: object) -> RoomEvent:
    return RoomEvent(
        room_id="r1",
        source=EventSource(
            channel_id="wa-personal",
            channel_type=ChannelType.WHATSAPP_PERSONAL,
        ),
        content=content,  # type: ignore[arg-type]
    )


# =============================================================================
# Test JID building
# =============================================================================


class TestBuildJid:
    def test_plain_phone(self) -> None:
        assert _build_jid_str("1234567890") == "1234567890@s.whatsapp.net"

    def test_phone_with_plus(self) -> None:
        assert _build_jid_str("+1234567890") == "1234567890@s.whatsapp.net"

    def test_already_jid(self) -> None:
        assert _build_jid_str("1234567890@s.whatsapp.net") == "1234567890@s.whatsapp.net"


# =============================================================================
# Test provider
# =============================================================================


@patch(
    "roomkit.providers.whatsapp.personal._build_jid",
    side_effect=_build_jid_str,
)
class TestWhatsAppPersonalProvider:
    def test_constructor_stores_source(self, _mock_jid: MagicMock) -> None:
        source = _make_source()
        provider = WhatsAppPersonalProvider(source)
        assert provider._source is source

    def test_name_property(self, _mock_jid: MagicMock) -> None:
        source = _make_source()
        provider = WhatsAppPersonalProvider(source)
        assert provider.name == "whatsapp-personal"

    @pytest.mark.parametrize(
        "content",
        [
            TextContent(body="Hello"),
            # A rich text goes as its plain text, where it was refused as an
            # unsupported content (RMK-2415).
            RichContent(body="**Hello**", plain_text="Hello"),
            RichContent(body="Hello"),
        ],
        ids=["text", "rich", "rich-without-plain-text"],
    )
    async def test_send_text_content(self, _mock_jid: MagicMock, content: EventContent) -> None:
        source = _make_source()
        provider = WhatsAppPersonalProvider(source)
        event = _make_event(content)

        result = await provider.send(event, "+1234567890")

        assert result.success is True
        assert result.provider_message_id is not None
        source.client.send_message.assert_called_once_with(
            "1234567890@s.whatsapp.net",
            "Hello",
        )

    async def test_send_media_content_image(self, _mock_jid: MagicMock) -> None:
        source = _make_source()
        provider = WhatsAppPersonalProvider(source)
        event = _make_event(
            MediaContent(
                url="https://example.com/photo.jpg",
                mime_type="image/jpeg",
                caption="A photo",
            )
        )

        result = await provider.send(event, "1234567890")

        assert result.success is True
        source.client.send_image.assert_called_once_with(
            "1234567890@s.whatsapp.net",
            "https://example.com/photo.jpg",
            caption="A photo",
        )

    @pytest.mark.parametrize(
        "content",
        [_REFERENCE, CompositeContent(parts=[TextContent(body="Look"), _REFERENCE])],
        ids=["media", "composite"],
    )
    async def test_a_media_reference_is_refused_never_opened(
        self, _mock_jid: MagicMock, content: EventContent
    ) -> None:
        # Neonize opens any string that is not a link as a local file: a
        # reference the application resolves (RFC §6.4) must not reach it.
        source = _make_source()
        provider = WhatsAppPersonalProvider(source)
        event = _make_event(content)

        result = await provider.send(event, "1234567890")

        assert result.success is False
        assert "reference" in (result.error or "")
        # Refused before any message, a composite's text included: a retry
        # would meet the same reference (RMK-2415).
        assert result.metadata == {"retryable": False}
        assert source.client.mock_calls == []

    async def test_a_link_in_capitals_is_never_opened_as_a_file(
        self, _mock_jid: MagicMock
    ) -> None:
        # Neonize fetches only what matches ^https?:// and opens anything else
        # as a local path: "HTTP://../../secret.txt" was read from disk and
        # sent to the recipient.
        source = _make_source()
        provider = WhatsAppPersonalProvider(source)
        event = _make_event(MediaContent(url="HTTP://../../secret.txt", mime_type="image/jpeg"))

        await provider.send(event, "1234567890")

        sent = source.client.send_image.call_args.args[1]
        assert re.match(r"^https?://", sent)

    async def test_a_data_uri_is_sent_as_bytes(self, _mock_jid: MagicMock) -> None:
        source = _make_source()
        provider = WhatsAppPersonalProvider(source)
        event = _make_event(
            MediaContent(url="data:image/png;base64,iVBORw0K", mime_type="image/png")
        )

        result = await provider.send(event, "1234567890")

        assert result.success is True
        sent = source.client.send_image.call_args.args[1]
        assert isinstance(sent, bytes) and sent.startswith(b"\x89PNG")

    @pytest.mark.parametrize(
        "content",
        [
            MediaContent(url=f"data:image/png;base64,{_UNDECODABLE}", mime_type="image/png"),
            MediaContent(
                url=f"data:application/pdf;base64,{_UNDECODABLE}",
                mime_type="application/pdf",
                filename="a.pdf",
            ),
            AudioContent(url=f"data:audio/ogg;base64,{_UNDECODABLE}", mime_type="audio/ogg"),
            VideoContent(url=f"data:video/mp4;base64,{_UNDECODABLE}", mime_type="video/mp4"),
            CompositeContent(
                parts=[
                    TextContent(body="Two photos"),
                    MediaContent(url="data:image/png;base64,iVBORw0K", mime_type="image/png"),
                    MediaContent(
                        url=f"data:image/png;base64,{_UNDECODABLE}", mime_type="image/png"
                    ),
                ]
            ),
        ],
        ids=["picture", "document", "audio", "video", "composite"],
    )
    async def test_a_data_uri_that_does_not_decode_is_refused_final_before_any_message(
        self, _mock_jid: MagicMock, content: EventContent, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Through the kit, under a retry policy: a media whose ``data:`` URI
        does not decode is refused with invalid_media, final, before neonize
        sends anything, a composite's picture before it included, as Discord
        and Messenger refuse it (RMK-2402). Its ValueError's words were its
        error code (RMK-2419)."""
        source = _make_source()
        provider = WhatsAppPersonalProvider(source)
        sends: list[RoomEvent] = []
        send = provider.send

        async def counted(event: RoomEvent, to: str) -> object:
            sends.append(event)
            return await send(event, to)

        monkeypatch.setattr(provider, "send", counted)
        channel = WhatsAppPersonalChannel("wa", provider=provider)
        kit = RoomKit()
        kit.register_channel(WebSocketChannel("app"))
        kit.register_channel(channel)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "app")
        await kit.attach_channel(
            "r1",
            "wa",
            metadata={channel.recipient_key: "+15145559999"},
            retry_policy=RetryPolicy(max_retries=2, base_delay_seconds=0.001),
        )

        sent = await kit.send_event("r1", "app", content, participant_id="u1")
        stored = await kit.store.get_event(sent.id)
        await kit.close()

        assert len(sends) == 1
        assert stored is not None
        failed = stored.delivery_results["wa"]
        assert (failed["error"]["code"], failed["error"]["retryable"]) == ("invalid_media", False)
        for method in ("send_message", "send_image", "send_document", "send_audio", "send_video"):
            getattr(source.client, method).assert_not_called()

    @pytest.mark.parametrize("caption", [None, "Invoice 42"], ids=["no-caption", "caption"])
    async def test_send_media_content_document(
        self, _mock_jid: MagicMock, caption: str | None
    ) -> None:
        """A document goes with its caption, which was dropped (RMK-2415)."""
        source = _make_source()
        provider = WhatsAppPersonalProvider(source)
        event = _make_event(
            MediaContent(
                url="https://example.com/report.pdf",
                mime_type="application/pdf",
                filename="report.pdf",
                caption=caption,
            )
        )

        result = await provider.send(event, "1234567890")

        assert result.success is True
        source.client.send_document.assert_called_once_with(
            "1234567890@s.whatsapp.net",
            "https://example.com/report.pdf",
            caption=caption or "",
            filename="report.pdf",
        )

    async def test_send_audio_content(self, _mock_jid: MagicMock) -> None:
        source = _make_source()
        provider = WhatsAppPersonalProvider(source)
        event = _make_event(
            AudioContent(url="https://example.com/voice.ogg", mime_type="audio/ogg")
        )

        result = await provider.send(event, "1234567890")

        assert result.success is True
        source.client.build_audio_message.assert_called_once_with(
            "https://example.com/voice.ogg",
            ptt=True,
        )
        # Mimetype should be patched from "audio/ogg" to "audio/ogg; codecs=opus"
        audio_msg = source.client.build_audio_message.return_value
        assert audio_msg.audioMessage.mimetype == "audio/ogg; codecs=opus"
        source.client.send_message.assert_called_once_with(
            "1234567890@s.whatsapp.net",
            audio_msg,
        )

    async def test_send_video_content(self, _mock_jid: MagicMock) -> None:
        source = _make_source()
        provider = WhatsAppPersonalProvider(source)
        event = _make_event(VideoContent(url="https://example.com/video.mp4"))

        result = await provider.send(event, "1234567890")

        assert result.success is True
        source.client.send_video.assert_called_once_with(
            "1234567890@s.whatsapp.net",
            "https://example.com/video.mp4",
        )

    @needs_libmagic
    async def test_send_location_content(self, _mock_jid: MagicMock) -> None:
        source = _make_source()
        provider = WhatsAppPersonalProvider(source)
        event = _make_event(LocationContent(latitude=45.5, longitude=-73.5, label="Montreal"))

        result = await provider.send(event, "1234567890")

        assert result.success is True
        # neonize has no send_location: a location goes out as a Message.
        jid, message = source.client.send_message.call_args.args
        assert jid == "1234567890@s.whatsapp.net"
        assert message.locationMessage.degreesLatitude == 45.5
        assert message.locationMessage.degreesLongitude == -73.5
        assert message.locationMessage.name == "Montreal"

    async def test_typing_and_read_receipts_hand_the_source_jid_strings(
        self, _mock_jid: MagicMock
    ) -> None:
        """The source parses a JID string itself; a JID object made it fail."""
        source = _make_source()
        source.send_composing = AsyncMock()
        source.send_paused = AsyncMock()
        source.mark_read = AsyncMock()
        provider = WhatsAppPersonalProvider(source)

        await provider.send_typing("+15550000001")
        await provider.send_typing("+15550000001", is_typing=False)
        await provider.mark_read(["m1"], chat="+15550000001", sender="123@lid")

        source.send_composing.assert_awaited_once_with("15550000001@s.whatsapp.net", media="text")
        source.send_paused.assert_awaited_once_with("15550000001@s.whatsapp.net")
        source.mark_read.assert_awaited_once_with(
            ["m1"], chat="15550000001@s.whatsapp.net", sender="123@lid"
        )

    async def test_send_when_disconnected(self, _mock_jid: MagicMock) -> None:
        source = _make_source(connected=False)
        provider = WhatsAppPersonalProvider(source)
        event = _make_event(TextContent(body="Hello"))

        result = await provider.send(event, "1234567890")

        assert result.success is False
        assert "not connected" in (result.error or "")

    async def test_send_unsupported_content(self, _mock_jid: MagicMock) -> None:
        source = _make_source()
        provider = WhatsAppPersonalProvider(source)
        event = _make_event(SystemContent(body="system message"))

        result = await provider.send(event, "1234567890")

        assert result.success is False
        assert result.error == "Unsupported content type: SystemContent"
        assert result.metadata == {"retryable": False}
        assert source.client.mock_calls == []

    @pytest.mark.parametrize(
        "content",
        [
            TextContent(body=""),
            CompositeContent(parts=[TextContent(body=""), RichContent(body="")]),
            CompositeContent(parts=[ToolCallContent(tool_name="lookup", tool_id="t1")]),
        ],
        ids=["text", "composite", "tool-call-alone-in-a-composite"],
    )
    async def test_nothing_to_send_is_refused_before_any_message(
        self, _mock_jid: MagicMock, content: EventContent
    ) -> None:
        """As every other transport refuses it (RMK-2415): an empty text
        reached neonize, and a composite of empty texts sent nothing and
        answered a success."""
        source = _make_source()
        provider = WhatsAppPersonalProvider(source)

        result = await provider.send(_make_event(content), "1234567890")

        assert (result.success, result.error, result.metadata) == (
            False,
            "empty_message",
            {"retryable": False},
        )
        assert source.client.mock_calls == []

    @pytest.mark.parametrize(
        ("content", "method", "failure"),
        [
            (TextContent(body="Hello"), "send_message", "worded"),
            (_PICTURE, "send_image", "reset"),
        ],
        ids=["text-worded", "media-reset"],
    )
    async def test_send_handles_exception(
        self, _mock_jid: MagicMock, content: EventContent, method: str, failure: str
    ) -> None:
        raised, error = _FAILURES[failure]
        source = _make_source()
        setattr(source.client, method, AsyncMock(side_effect=raised()))
        provider = WhatsAppPersonalProvider(source)

        result = await provider.send(_make_event(content), "1234567890")

        assert (result.success, result.error) == (False, error)

    @pytest.mark.parametrize("failure", list(_FAILURES))
    async def test_a_media_failing_after_another_went_out_is_final(
        self, _mock_jid: MagicMock, failure: str
    ) -> None:
        """A composite goes out as one message per media; a retry re-sends
        them all, so once one went out the failure is final and names the
        ones sent (RMK-2404)."""
        raised, error = _FAILURES[failure]
        source = _make_source()
        first = _make_resp()
        source.client.send_image = AsyncMock(side_effect=[first, raised()])
        provider = WhatsAppPersonalProvider(source)
        photos = [
            MediaContent(url=f"https://example.com/{name}.jpg", mime_type="image/jpeg")
            for name in ("a", "b")
        ]
        event = _make_event(CompositeContent(parts=photos))

        result = await provider.send(event, "1234567890")

        assert (result.success, result.error) == (False, error)
        assert result.provider_message_id == "msg-001"
        assert result.metadata == {"retryable": False, "sent_message_ids": ["msg-001"]}

    @pytest.mark.parametrize(
        ("answers", "listener", "reported"),
        [
            (["wa-1", "wa-2", "wa-3"], "plain", ["wa-1", "wa-2", "wa-3"]),
            (["wa-1", "wa-2", None], "plain", ["wa-1", "wa-2"]),
            ([None], "plain", []),
            (["wa-1", "", "wa-3"], "plain", ["wa-1", "wa-3"]),
            (["wa-1", "wa-2", "wa-3"], "coroutine", ["wa-1", "wa-2", "wa-3"]),
            (["wa-1", "wa-2", "wa-3"], "raising", ["wa-1", "wa-2", "wa-3"]),
        ],
        ids=[
            *["all-sent", "third-fails", "first-fails", "one-without-id"],
            *["async-listener", "listener-raises"],
        ],
    )
    async def test_on_sent_hears_of_every_message_a_send_put_out(
        self,
        _mock_jid: MagicMock,
        answers: list[str | None],
        listener: str,
        reported: list[str],
    ) -> None:
        """A composite goes out as one message per media: on_sent hears of
        each one that went out, in order, the send whole or failed part way
        (RMK-2414), and not of one neonize answered without an id. A
        coroutine it returns is awaited, and its failure on one message
        leaves it told of the next. It heard of the last one only, and of
        none once a media failed. *answers* are the ids neonize gives each
        media, ``None`` for one that fails."""
        source = _make_source()
        answered = iter(answers)

        async def send_image(jid: str, image: str, caption: str = "") -> MagicMock:
            message_id = next(answered)
            if message_id is None:
                raise RuntimeError("network error")
            return MagicMock(ID=message_id)

        source.client.send_image = send_image
        provider = WhatsAppPersonalProvider(source)
        heard: list[tuple[str, str]] = []

        def hear(event_id: str, message_id: str) -> None:
            heard.append((event_id, message_id))
            if listener == "raising" and len(heard) == 1:
                raise RuntimeError("the host failed")

        async def hear_later(event_id: str, message_id: str) -> None:
            hear(event_id, message_id)

        provider.on_sent = hear_later if listener == "coroutine" else hear
        channel = WhatsAppPersonalChannel("wa", provider=provider)
        kit = RoomKit()
        kit.register_channel(WebSocketChannel("app"))
        kit.register_channel(channel)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "app")
        await kit.attach_channel("r1", "wa", metadata={channel.recipient_key: "+15145559999"})
        photos = [
            MediaContent(url=f"https://example.com/{n}.jpg", mime_type="image/jpeg")
            for n in range(3)
        ]

        event = await kit.send_event(
            "r1",
            "app",
            CompositeContent(parts=photos),
            participant_id="u1",
        )
        await kit.close()

        assert heard == [(event.id, message_id) for message_id in reported]

    async def test_a_composite_sent_whole_answers_with_its_first_message(
        self, _mock_jid: MagicMock
    ) -> None:
        """A composite sent whole answers with its first message's id, and
        lists every message's, as a failure after one went out does
        (RMK-2404)."""
        source = _make_source()
        source.client.send_image = AsyncMock(
            side_effect=[MagicMock(ID=f"wa-{n}") for n in (1, 2, 3)]
        )
        provider = WhatsAppPersonalProvider(source)
        photos = [
            MediaContent(url=f"https://example.com/{n}.jpg", mime_type="image/jpeg")
            for n in range(3)
        ]
        event = _make_event(CompositeContent(parts=photos))

        result = await provider.send(event, "1234567890")

        assert (result.success, result.provider_message_id) == (True, "wa-1")
        assert result.metadata == {"sent_message_ids": ["wa-1", "wa-2", "wa-3"]}

    async def test_close_is_noop(self, _mock_jid: MagicMock) -> None:
        source = _make_source()
        provider = WhatsAppPersonalProvider(source)
        # Should not raise
        await provider.close()


@patch(
    "roomkit.providers.whatsapp.personal._build_jid",
    side_effect=_build_jid_str,
)
class TestWhatsAppPersonalComposites:
    """A composite goes out part by part, in order, each as that part alone
    is sent, none dropped, and a text is never folded into a media's
    caption, as Telegram, Discord and Messenger send it (RMK-2415)."""

    @pytest.mark.parametrize(
        ("parts", "calls"),
        [
            (
                [TextContent(body="Here it is"), _PICTURE, TextContent(body="And more")],
                [
                    call.send_message(_JID, "Here it is"),
                    call.send_image(_JID, _PNG, caption=""),
                    call.send_message(_JID, "And more"),
                ],
            ),
            (
                [TextContent(body="Hello"), TextContent(body="And more")],
                [call.send_message(_JID, "Hello"), call.send_message(_JID, "And more")],
            ),
            (
                [
                    MediaContent(url=_PNG, mime_type="image/png", caption="Look"),
                    TextContent(body="And more"),
                ],
                [call.send_image(_JID, _PNG, caption="Look"), call.send_message(_JID, "And more")],
            ),
            (
                [
                    RichContent(body="**Pick**", plain_text="Pick"),
                    MediaContent(url=_PNG, mime_type="image/png", caption="Look"),
                ],
                [call.send_message(_JID, "Pick"), call.send_image(_JID, _PNG, caption="Look")],
            ),
            (
                [
                    CompositeContent(parts=[TextContent(body="Hello"), TextContent(body="")]),
                    VideoContent(url="https://cdn.example.com/a.mp4"),
                ],
                [
                    call.send_message(_JID, "Hello"),
                    call.send_video(_JID, "https://cdn.example.com/a.mp4"),
                ],
            ),
            (
                # A document shows no caption: the text is a message of its own.
                [
                    TextContent(body="The invoice"),
                    MediaContent(url="https://cdn.example.com/a.pdf", mime_type="application/pdf"),
                ],
                [
                    call.send_message(_JID, "The invoice"),
                    call.send_document(
                        _JID, "https://cdn.example.com/a.pdf", caption="", filename="file"
                    ),
                ],
            ),
            (
                # A system message goes as its text, as Telegram sends it,
                # where the composite was refused.
                [
                    SystemContent(body="Call transferred"),
                    TextContent(body="Hi"),
                    ToolCallContent(tool_name="lookup", tool_id="t1"),
                    _PICTURE,
                ],
                [
                    call.send_message(_JID, "Call transferred"),
                    call.send_message(_JID, "Hi"),
                    call.send_image(_JID, _PNG, caption=""),
                ],
            ),
        ],
        ids=[
            "text-picture-text",
            "two-texts",
            "captioned-picture-then-text",
            "rich-and-captioned-picture",
            "nested-and-video",
            "text-and-document",
            "system-and-tool-call",
        ],
    )
    async def test_a_composite_sends_every_part_in_order(
        self, _mock_jid: MagicMock, parts: list[EventContent], calls: list[Any]
    ) -> None:
        source = _make_source()
        provider = WhatsAppPersonalProvider(source)

        result = await provider.send(_make_event(CompositeContent(parts=parts)), "1234567890")

        assert result.success is True
        assert source.client.mock_calls == calls

    async def test_a_composite_with_a_picture_reaches_whatsapp_through_the_kit(
        self, _mock_jid: MagicMock
    ) -> None:
        """Through the kit, as an integrator sends it: each part is a
        message of its own, in order, the text before the picture never its
        caption, and the text after it reaching the chat too, where it was
        dropped (RMK-2415); on_sent hears of every message (RMK-2414)."""
        source = _make_source()
        source.client.send_message.side_effect = [
            SimpleNamespace(ID="wa-1"),
            SimpleNamespace(ID="wa-3"),
        ]
        source.client.send_image.return_value = SimpleNamespace(ID="wa-2")
        provider = WhatsAppPersonalProvider(source)
        heard: list[str] = []
        provider.on_sent = lambda _event_id, message_id: heard.append(message_id)
        channel = WhatsAppPersonalChannel("wa", provider=provider)
        kit = RoomKit()
        kit.register_channel(WebSocketChannel("app"))
        kit.register_channel(channel)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "app")
        await kit.attach_channel("r1", "wa", metadata={channel.recipient_key: "+1234567890"})
        content = CompositeContent(
            parts=[TextContent(body="Here it is"), _PICTURE, TextContent(body="And more")]
        )

        sent = await kit.send_event("r1", "app", content, participant_id="u1")
        stored = await kit.store.get_event(sent.id)
        await kit.close()

        assert stored is not None
        # The delivery kept WhatsApp's ids, which a change of it names
        # (RFC §5.13).
        kept = stored.delivery_results["wa"]
        assert kept["status"] == "sent"
        assert kept["provider_result"]["metadata"]["sent_message_ids"] == ["wa-1", "wa-2", "wa-3"]
        assert source.client.mock_calls == [
            call.send_message(_JID, "Here it is"),
            call.send_image(_JID, _PNG, caption=""),
            call.send_message(_JID, "And more"),
        ]
        assert heard == ["wa-1", "wa-2", "wa-3"]


@patch(
    "roomkit.providers.whatsapp.personal._build_jid",
    side_effect=_build_jid_str,
)
class TestWhatsAppPersonalChanges:
    """An edit or a delete of a message the account sent, by the id
    WhatsApp gave it (RFC §6.6, Appendix A.4)."""

    @needs_libmagic
    async def test_a_message_is_edited_then_revoked_by_its_whatsapp_id_through_the_kit(
        self, _mock_jid: MagicMock
    ) -> None:
        """As an integrator changes a message: the channel declares the
        changes its provider makes, the message's delivery keeps WhatsApp's
        id, and the edit and the delete name it, the delete revoking it for
        everyone as the account that sent it."""
        source = _make_source()
        source.client.send_message.return_value = SimpleNamespace(ID="wa-1")
        source.client.get_me.return_value = SimpleNamespace(JID="me@s.whatsapp.net")
        channel = WhatsAppPersonalChannel("wa", provider=WhatsAppPersonalProvider(source))
        kit = RoomKit()
        kit.register_channel(WebSocketChannel("app"))
        kit.register_channel(channel)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "app")
        await kit.attach_channel("r1", "wa", metadata={channel.recipient_key: "+1234567890"})

        hello = await kit.send_event("r1", "app", TextContent(body="Hello"), participant_id="u1")
        edit = EditContent(target_event_id=hello.id, new_content=TextContent(body="Hello, fixed"))
        await kit.send_event("r1", "app", edit, event_type=EventType.EDIT, participant_id="u1")
        delete = DeleteContent(target_event_id=hello.id)
        await kit.send_event("r1", "app", delete, event_type=EventType.DELETE, participant_id="u1")
        await kit.close()

        client = source.client
        assert client.send_message.call_args_list == [call(_JID, "Hello")]
        [(jid, message_id, message)] = [c.args for c in client.edit_message.call_args_list]
        assert (jid, message_id, message.conversation) == (_JID, "wa-1", "Hello, fixed")
        assert client.revoke_message.call_args_list == [call(_JID, "me@s.whatsapp.net", "wa-1")]

    async def test_a_revoke_failing_once_one_message_is_gone_is_final(
        self, _mock_jid: MagicMock
    ) -> None:
        """A retry would revoke the first message again."""
        source = _make_source()
        source.client.get_me.return_value = SimpleNamespace(JID="me@s.whatsapp.net")
        source.client.revoke_message.side_effect = [SimpleNamespace(ID="r"), Exception("gone")]
        provider = WhatsAppPersonalProvider(source)
        delete = DeleteContent(target_event_id="e1", target_provider_message_ids=["wa-1", "wa-2"])

        result = await provider.send(_make_event(delete), "1234567890")

        assert (result.success, result.error, result.metadata) == (
            False,
            "gone",
            {"retryable": False},
        )

    @pytest.mark.parametrize(
        "change",
        [
            EditContent(target_event_id="e1", new_content=TextContent(body="Hi")),
            EditContent(
                target_event_id="e1",
                new_content=TextContent(body="Hi"),
                target_provider_message_ids=["wa-1", "wa-2"],
            ),
            EditContent(
                target_event_id="e1",
                new_content=_PICTURE,
                target_provider_message_ids=["wa-1"],
            ),
            DeleteContent(target_event_id="e1"),
        ],
        ids=["edit-of-no-id", "edit-of-two", "edit-to-a-picture", "delete-of-no-id"],
    )
    async def test_a_change_it_cannot_make_is_refused_final_before_any_message(
        self, _mock_jid: MagicMock, change: EditContent | DeleteContent
    ) -> None:
        source = _make_source()
        provider = WhatsAppPersonalProvider(source)

        result = await provider.send(_make_event(change), "1234567890")

        assert (result.success, result.error, result.metadata) == (
            False,
            "unsupported_change",
            {"retryable": False},
        )
        assert source.client.mock_calls == []
