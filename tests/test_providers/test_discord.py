"""Tests for the Discord bot provider and gateway source."""

from __future__ import annotations

import warnings
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from roomkit.channels import DiscordChannel, WebSocketChannel
from roomkit.core.framework import RoomKit
from roomkit.models.channel import RetryPolicy
from roomkit.models.delivery import InboundMessage
from roomkit.models.enums import ChannelType
from roomkit.models.event import (
    ChannelData,
    CompositeContent,
    EventContent,
    EventSource,
    MediaContent,
    RichContent,
    RoomEvent,
    TextContent,
)
from roomkit.providers.discord import (
    DiscordBotProvider,
    DiscordConfig,
    MockDiscordProvider,
)
from roomkit.sources.base import SourceStatus
from roomkit.sources.discord import (
    DiscordGatewaySource,
    default_message_parser,
    parse_discord_message,
)

with warnings.catch_warnings():
    # discord.py imports the stdlib audioop, which Python 3.12 deprecates; the
    # source above has imported it already, under the same filter.
    warnings.simplefilter("ignore", DeprecationWarning)
    import aiohttp
    import discord
    from aiohttp.client_reqrep import ConnectionKey

# =============================================================================
# Helpers
# =============================================================================


def _make_message(
    *,
    message_id: int = 123,
    content: str = "hello world",
    author_id: int = 42,
    author_bot: bool = False,
    attachments: list[Any] | None = None,
    reference_id: int | None = None,
) -> SimpleNamespace:
    """Build a duck-typed stand-in for a ``discord.Message``."""
    author = SimpleNamespace(id=author_id, name="alice", display_name="Alice", bot=author_bot)
    reference = SimpleNamespace(message_id=reference_id) if reference_id else None
    return SimpleNamespace(
        id=message_id,
        content=content,
        author=author,
        channel=SimpleNamespace(id=999, name="general"),
        guild=SimpleNamespace(id=777),
        attachments=attachments or [],
        reference=reference,
    )


def _make_attachment(
    *, url: str = "https://cdn.discord.com/a.png", content_type: str = "image/png"
) -> SimpleNamespace:
    return SimpleNamespace(url=url, content_type=content_type, filename="a.png", size=1024)


def _make_channel_mock(channel_id: int = 999, sent_id: int = 555) -> MagicMock:
    channel = MagicMock(spec=discord.TextChannel)
    channel.id = channel_id
    channel.send = AsyncMock(return_value=SimpleNamespace(id=sent_id))
    reacted = MagicMock()
    reacted.add_reaction = AsyncMock()
    channel.fetch_message = AsyncMock(return_value=reacted)
    return channel


def _make_source(*, connected: bool = True, channel: MagicMock | None = None) -> MagicMock:
    """Build a fake DiscordGatewaySource exposing a mock discord client."""
    ch = channel or _make_channel_mock()
    client = MagicMock()
    client.get_channel = MagicMock(return_value=ch)
    client.fetch_channel = AsyncMock(return_value=ch)
    source = MagicMock()
    source.status = SourceStatus.CONNECTED if connected else SourceStatus.STOPPED
    source.client = client
    return source


def _response(status: int) -> SimpleNamespace:
    """What ``discord.HTTPException`` reads of an aiohttp response."""
    return SimpleNamespace(
        status=status,
        reason={403: "Forbidden", 404: "Not Found"}.get(status, "Internal Server Error"),
    )


def _make_event(content: Any, **channel_data: Any) -> RoomEvent:
    return RoomEvent(
        room_id="r1",
        source=EventSource(channel_id="discord-main", channel_type=ChannelType.DISCORD),
        content=content,
        channel_data=ChannelData(**channel_data) if channel_data else ChannelData(),
    )


def _sent(channel: MagicMock) -> list[dict[str, Any]]:
    """The keyword arguments of each message sent to *channel*, an embed as
    its description and a file as its name."""
    shown: list[dict[str, Any]] = []
    for call in channel.send.call_args_list:
        kwargs = dict(call.kwargs)
        if "embed" in kwargs:
            kwargs["embed"] = kwargs["embed"].description
        if "file" in kwargs:
            kwargs["file"] = kwargs["file"].filename
        kwargs.pop("reference", None)
        shown.append(kwargs)
    return shown


def _numbering(channel: MagicMock) -> None:
    """Have *channel* answer its messages with the ids 1, 2, 3..."""
    channel.send = AsyncMock(side_effect=[SimpleNamespace(id=n) for n in range(1, 10)])


A_PNG = "https://cdn.discord.com/a.png"
B_PNG = "https://cdn.discord.com/b.png"
# A one-pixel PNG, as RoomKit carries an image it holds the bytes of.
PNG_URI = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
    "+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


def _url_of_length(length: int) -> str:
    """An http(s) picture URL *length* characters long."""
    stem = "https://cdn.discord.com/"
    return stem + "a" * (length - len(stem) - len(".png")) + ".png"


def _refusing_past_2000(channel: MagicMock) -> None:
    """Have *channel* answer as Discord does a content past its documented
    2000 characters: ``400 Bad Request``, error code 50035."""

    async def send(**kwargs: Any) -> SimpleNamespace:
        if len(kwargs.get("content") or "") > 2000:
            raise discord.HTTPException(
                SimpleNamespace(status=400, reason="Bad Request"),
                {
                    "code": 50035,
                    "message": "Invalid Form Body\nIn content: Must be 2000 or fewer in length.",
                },
            )
        return SimpleNamespace(id=555)

    channel.send = AsyncMock(side_effect=send)


# =============================================================================
# Config
# =============================================================================


class TestDiscordConfig:
    def test_requires_token(self) -> None:
        with pytest.raises(ValueError):
            DiscordConfig()  # type: ignore[call-arg]

    def test_defaults(self) -> None:
        cfg = DiscordConfig(bot_token="secret")
        assert cfg.bot_token.get_secret_value() == "secret"
        assert cfg.intents_message_content is True
        assert cfg.ignore_bots is True


# =============================================================================
# Inbound parsing
# =============================================================================


class TestParseDiscordMessage:
    def test_text_message(self) -> None:
        msg = parse_discord_message(_make_message(), "discord-main", bot_user_id=1)
        assert msg is not None
        assert msg.sender_id == "42"
        assert isinstance(msg.content, TextContent)
        assert msg.content.body == "hello world"
        assert msg.external_id == "123"
        assert msg.idempotency_key == "123"

    def test_metadata(self) -> None:
        msg = parse_discord_message(_make_message(), "discord-main")
        assert msg is not None
        assert msg.metadata["guild_id"] == "777"
        assert msg.metadata["channel_id"] == "999"
        assert msg.metadata["channel_name"] == "general"
        assert msg.metadata["author_name"] == "Alice"
        assert msg.metadata["author_bot"] is False

    def test_attachment_becomes_media(self) -> None:
        msg = parse_discord_message(
            _make_message(content="look", attachments=[_make_attachment()]),
            "discord-main",
        )
        assert msg is not None
        assert isinstance(msg.content, MediaContent)
        assert msg.content.url == "https://cdn.discord.com/a.png"
        assert msg.content.mime_type == "image/png"
        assert msg.content.caption == "look"

    def test_multiple_attachments_recorded(self) -> None:
        atts = [_make_attachment(), _make_attachment(url="https://cdn.discord.com/b.png")]
        msg = parse_discord_message(_make_message(content="", attachments=atts), "discord-main")
        assert msg is not None
        assert msg.metadata["attachment_urls"] == [
            "https://cdn.discord.com/a.png",
            "https://cdn.discord.com/b.png",
        ]

    def test_skips_own_messages(self) -> None:
        msg = _make_message(author_id=99)
        assert parse_discord_message(msg, "discord-main", bot_user_id=99) is None

    def test_skips_other_bots_by_default(self) -> None:
        msg = _make_message(author_bot=True)
        assert parse_discord_message(msg, "discord-main", ignore_bots=True) is None

    def test_keeps_bots_when_allowed(self) -> None:
        msg = _make_message(author_bot=True)
        assert parse_discord_message(msg, "discord-main", ignore_bots=False) is not None

    def test_empty_message_is_skipped(self) -> None:
        msg = _make_message(content="", attachments=[])
        assert parse_discord_message(msg, "discord-main") is None

    def test_reply_maps_to_thread_id(self) -> None:
        msg = parse_discord_message(_make_message(reference_id=888), "discord-main")
        assert msg is not None
        assert msg.thread_id == "888"

    def test_default_parser_binds_channel(self) -> None:
        parser = default_message_parser("discord-main", ignore_bots=True)
        msg = parser(_make_message(), 1)
        assert msg is not None
        assert msg.channel_id == "discord-main"


# =============================================================================
# Mock provider
# =============================================================================


class TestMockDiscordProvider:
    async def test_send_records(self) -> None:
        provider = MockDiscordProvider()
        result = await provider.send(_make_event(TextContent(body="hi")), to="999")
        assert result.success
        assert provider.sent[0]["to"] == "999"

    async def test_reaction_records(self) -> None:
        provider = MockDiscordProvider()
        await provider.send_reaction("999", "123", "👍")
        assert provider.reactions == [{"channel_id": "999", "message_id": "123", "emoji": "👍"}]


# =============================================================================
# Bot provider (outbound via shared client)
# =============================================================================


class TestDiscordBotProvider:
    async def test_send_text(self) -> None:
        source = _make_source()
        provider = DiscordBotProvider(source)
        result = await provider.send(_make_event(TextContent(body="hi there")), to="999")
        assert result.success
        assert result.provider_message_id == "555"
        source.client.get_channel.assert_called_once_with(999)
        _, kwargs = source.client.get_channel.return_value.send.call_args
        assert kwargs["content"] == "hi there"

    @pytest.mark.parametrize(
        "content",
        [TextContent(body=""), CompositeContent(parts=[TextContent(body="")])],
        ids=["empty-text", "empty-composite"],
    )
    async def test_an_event_with_nothing_to_send_is_refused_final(
        self, content: EventContent
    ) -> None:
        """Nothing to send is a refusal no retry can mend: final, and no
        message is sent (RMK-2402)."""
        source = _make_source()
        provider = DiscordBotProvider(source)
        result = await provider.send(_make_event(content), to="999")
        assert (result.success, result.error, result.metadata) == (
            False,
            "empty_message",
            {"retryable": False},
        )
        source.client.get_channel.return_value.send.assert_not_called()

    async def test_send_rich_becomes_embed(self) -> None:
        source = _make_source()
        provider = DiscordBotProvider(source)
        await provider.send(_make_event(RichContent(body="**bold**")), to="999")
        _, kwargs = source.client.get_channel.return_value.send.call_args
        assert kwargs["embed"].description == "**bold**"

    async def test_send_media_url(self) -> None:
        source = _make_source()
        provider = DiscordBotProvider(source)
        content = MediaContent(
            url="https://cdn.discord.com/a.png", mime_type="image/png", caption="pic"
        )
        await provider.send(_make_event(content), to="999")
        _, kwargs = source.client.get_channel.return_value.send.call_args
        assert "https://cdn.discord.com/a.png" in kwargs["content"]

    @pytest.mark.parametrize(
        ("url_length", "caption", "kept"),
        [
            # 1966 characters left: the caption cut, ending with the marker.
            (33, "c" * 2000, "c" * 1963 + "..."),
            # Three left: a cut below four characters has no marker.
            (1996, "Look", "Loo"),
            # None left, or less than none: the URL alone.
            (1999, "Look", ""),
            (2000, "Look", ""),
        ],
        ids=["cut-with-marker", "cut-below-four", "no-room", "less-than-none"],
    )
    async def test_a_caption_is_cut_to_the_room_its_url_leaves(
        self, url_length: int, caption: str, kept: str
    ) -> None:
        """A picture sent by its URL is the caption, a newline and the URL in
        one content, of which Discord takes 2000 characters: the caption is
        cut to what the URL leaves, by RFC §6.6's rule, where Discord refused
        the message (400, 50035)."""
        channel = _make_channel_mock()
        _refusing_past_2000(channel)
        provider = DiscordBotProvider(_make_source(channel=channel))
        url = _url_of_length(url_length)
        content = MediaContent(url=url, mime_type="image/png", caption=caption)
        result = await provider.send(_make_event(content), to="999")
        assert result.success
        _, kwargs = channel.send.call_args
        assert kwargs["content"] == (f"{kept}\n{url}" if kept else url)

    @pytest.mark.parametrize("in_composite", [False, True])
    @pytest.mark.parametrize("caption", [None, "Look"])
    async def test_a_url_past_2000_characters_is_refused_before_discord_is_asked(
        self, caption: str | None, in_composite: bool
    ) -> None:
        """A URL that alone passes the 2000 characters of a content cannot
        be sent: a failed result, before any request, where Discord answered
        400 (50035); a composite's part alike, after a media that can be,
        before any part is sent."""
        source = _make_source()
        provider = DiscordBotProvider(source)
        media = MediaContent(url=_url_of_length(2001), mime_type="image/png", caption=caption)
        sendable = MediaContent(url=_url_of_length(33), mime_type="image/png")
        content: EventContent = (
            CompositeContent(parts=[TextContent(body="Here it is"), sendable, media])
            if in_composite
            else media
        )
        result = await provider.send(_make_event(content), to="999")
        assert not result.success
        assert result.error == "media_url_too_long"
        assert result.metadata == {"retryable": False}
        source.client.get_channel.assert_not_called()
        source.client.fetch_channel.assert_not_called()

    async def test_a_caption_at_max_length_reaches_discord_with_its_url(self) -> None:
        """Through the kit, as an integrator sends it: a picture whose caption
        is at the channel's max_length (2000 code points, here emoji), which
        the router lets through, reaches Discord with its URL, within the 2000
        code points Discord takes."""
        channel = _make_channel_mock()
        _refusing_past_2000(channel)
        discord_channel = DiscordChannel(
            "discord-main", provider=DiscordBotProvider(_make_source(channel=channel))
        )
        kit = RoomKit()
        kit.register_channel(WebSocketChannel("app"))
        kit.register_channel(discord_channel)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "app")
        await kit.attach_channel(
            "r1", "discord-main", metadata={discord_channel.recipient_key: "999"}
        )
        url = _url_of_length(33)
        caption = "\U0001f600" * 2000
        content = MediaContent(url=url, mime_type="image/png", caption=caption)
        sent = await kit.send_event("r1", "app", content, participant_id="u1")
        stored = await kit.store.get_event(sent.id)
        await kit.close()
        assert stored is not None
        # A delivery set that all succeeded records nothing on the event.
        assert stored.delivery_results == {}
        _, kwargs = channel.send.call_args
        assert kwargs["content"] == caption[:1963] + "...\n" + url

    @pytest.mark.parametrize(
        ("parts", "messages"),
        [
            (
                [TextContent(body="Here it is"), MediaContent(url=A_PNG, mime_type="image/png")],
                [{"content": "Here it is"}, {"content": A_PNG}],
            ),
            (
                [
                    MediaContent(url=A_PNG, mime_type="image/png"),
                    MediaContent(url=B_PNG, mime_type="image/png", caption="the second"),
                ],
                [{"content": A_PNG}, {"content": f"the second\n{B_PNG}"}],
            ),
            (
                [RichContent(body="**bold**"), MediaContent(url=PNG_URI, mime_type="image/png")],
                [{"embed": "**bold**"}, {"file": "attachment.png"}],
            ),
            (
                [
                    CompositeContent(parts=[TextContent(body="Hello"), TextContent(body="")]),
                    MediaContent(url=A_PNG, mime_type="image/png", caption="Look"),
                ],
                [{"content": "Hello"}, {"content": f"Look\n{A_PNG}"}],
            ),
        ],
        ids=["text-and-picture", "two-pictures", "rich-and-upload", "nested"],
    )
    async def test_a_composite_sends_its_parts_in_order(
        self, parts: list[EventContent], messages: list[dict[str, Any]]
    ) -> None:
        """Each part of a composite is a message of its own, sent as that
        part alone is, in order, where nothing was sent
        (``empty_message``); the result names the first message, and lists
        every message's id."""
        channel = _make_channel_mock()
        _numbering(channel)
        provider = DiscordBotProvider(_make_source(channel=channel))
        result = await provider.send(_make_event(CompositeContent(parts=parts)), to="999")
        assert result.success
        assert result.provider_message_id == "1"
        assert result.metadata == {"sent_message_ids": [str(n + 1) for n in range(len(messages))]}
        assert _sent(channel) == messages

    async def test_a_composite_s_reply_is_its_first_message(self) -> None:
        channel = _make_channel_mock()
        provider = DiscordBotProvider(_make_source(channel=channel))
        content = CompositeContent(
            parts=[TextContent(body="re"), MediaContent(url=A_PNG, mime_type="image/png")]
        )
        await provider.send(_make_event(content, thread_id="888"), to="999")
        first, second = channel.send.call_args_list
        assert first.kwargs["reference"].message_id == 888
        assert "reference" not in second.kwargs

    async def test_a_part_discord_refuses_ends_the_send_with_its_failure(self) -> None:
        """A message Discord refuses ends the send: its failure is the
        result, and no part after it is sent. A part went out before it, so
        the failure is final, whatever its status, and names the messages
        sent (RMK-2404)."""
        channel = _make_channel_mock()
        refusal = discord.HTTPException(_response(500), {"code": 0, "message": "Oops"})
        channel.send = AsyncMock(side_effect=[SimpleNamespace(id=1), refusal])
        provider = DiscordBotProvider(_make_source(channel=channel))
        content = CompositeContent(
            parts=[
                TextContent(body="Here it is"),
                MediaContent(url=A_PNG, mime_type="image/png"),
                TextContent(body="And more"),
            ]
        )
        result = await provider.send(_make_event(content), to="999")
        assert not result.success
        assert result.error == "500 Internal Server Error (error code: 0): Oops"
        assert result.provider_message_id == "1"
        assert result.metadata == {"retryable": False, "sent_message_ids": ["1"]}
        assert _sent(channel) == [{"content": "Here it is"}, {"content": A_PNG}]

    async def test_a_retry_policy_never_sends_a_part_twice(self) -> None:
        """Through the kit, under a retry policy: a composite whose second
        message Discord refuses with a 503 is not sent again, where each
        retry sent its first part again (RMK-2404)."""
        channel = _make_channel_mock()
        refusal = discord.HTTPException(_response(503), {"code": 0, "message": "Busy"})
        channel.send = AsyncMock(
            side_effect=[SimpleNamespace(id=1), refusal, *(SimpleNamespace(id=n) for n in (2, 3))]
        )
        discord_channel = DiscordChannel(
            "discord-main", provider=DiscordBotProvider(_make_source(channel=channel))
        )
        kit = RoomKit()
        kit.register_channel(WebSocketChannel("app"))
        kit.register_channel(discord_channel)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "app")
        await kit.attach_channel(
            "r1",
            "discord-main",
            metadata={discord_channel.recipient_key: "999"},
            retry_policy=RetryPolicy(max_retries=2, base_delay_seconds=0.001),
        )
        content = CompositeContent(
            parts=[
                TextContent(body="Here it is"),
                MediaContent(url=A_PNG, mime_type="image/png"),
                TextContent(body="And more"),
            ]
        )
        sent = await kit.send_event("r1", "app", content, participant_id="u1")
        stored = await kit.store.get_event(sent.id)
        await kit.close()

        assert _sent(channel) == [{"content": "Here it is"}, {"content": A_PNG}]
        assert stored is not None
        failed = stored.delivery_results["discord-main"]
        assert failed["status"] == "failed"
        assert failed["error"]["retryable"] is False
        assert failed["provider_message_id"] == "1"

    async def test_a_composite_with_a_picture_reaches_discord_through_the_kit(self) -> None:
        """Through the kit, as an integrator sends it: a text and a picture
        reach Discord as two messages, and the delivery succeeds, where it
        failed with ``empty_message``."""
        channel = _make_channel_mock()
        discord_channel = DiscordChannel(
            "discord-main", provider=DiscordBotProvider(_make_source(channel=channel))
        )
        kit = RoomKit()
        kit.register_channel(WebSocketChannel("app"))
        kit.register_channel(discord_channel)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "app")
        await kit.attach_channel(
            "r1", "discord-main", metadata={discord_channel.recipient_key: "999"}
        )
        content = CompositeContent(
            parts=[TextContent(body="Here it is"), MediaContent(url=A_PNG, mime_type="image/png")]
        )
        sent = await kit.send_event("r1", "app", content, participant_id="u1")
        stored = await kit.store.get_event(sent.id)
        await kit.close()
        assert stored is not None
        # A delivery set that all succeeded records nothing on the event.
        assert stored.delivery_results == {}
        assert _sent(channel) == [{"content": "Here it is"}, {"content": A_PNG}]

    @pytest.mark.parametrize("refusal", ["invalid_media", "channel_not_found"])
    async def test_a_refusal_a_retry_cannot_mend_is_sent_once(
        self, refusal: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Through the kit, under a retry policy: a picture whose data: URI
        does not decode, refused before Discord is asked, or a channel
        Discord does not know, is tried once and recorded final, where the
        policy tried it three times (RMK-2402)."""
        source = _make_source()
        content: Any = TextContent(body="hi")
        if refusal == "invalid_media":
            content = MediaContent(url="data:image/png;base64,QUJDM", mime_type="image/png")
        else:
            source.client.get_channel = MagicMock(return_value=None)
            source.client.fetch_channel = AsyncMock(
                side_effect=discord.NotFound(_response(404), {"message": "Unknown", "code": 10003})
            )
        provider = DiscordBotProvider(source)
        sends: list[RoomEvent] = []
        send = provider.send

        async def counted(event: RoomEvent, to: str) -> Any:
            sends.append(event)
            return await send(event, to)

        monkeypatch.setattr(provider, "send", counted)
        discord_channel = DiscordChannel("discord-main", provider=provider)
        kit = RoomKit()
        kit.register_channel(WebSocketChannel("app"))
        kit.register_channel(discord_channel)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "app")
        await kit.attach_channel(
            "r1",
            "discord-main",
            metadata={discord_channel.recipient_key: "999"},
            retry_policy=RetryPolicy(max_retries=2, base_delay_seconds=0.001),
        )
        sent = await kit.send_event("r1", "app", content, participant_id="u1")
        stored = await kit.store.get_event(sent.id)
        await kit.close()

        assert len(sends) == 1
        assert stored is not None
        failed = stored.delivery_results["discord-main"]
        assert (failed["error"]["code"], failed["error"]["retryable"]) == (refusal, False)

    async def test_a_text_data_uri_reaches_discord_as_its_bytes_through_the_kit(self) -> None:
        """Through the kit, as an integrator sends it: a ``data:`` URI not
        marked ``;base64`` is percent-encoded text (RFC 2397), uploaded as
        its bytes, where it was read as base64 and refused or garbled."""
        channel = _make_channel_mock()
        discord_channel = DiscordChannel(
            "discord-main", provider=DiscordBotProvider(_make_source(channel=channel))
        )
        kit = RoomKit()
        kit.register_channel(WebSocketChannel("app"))
        kit.register_channel(discord_channel)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "app")
        await kit.attach_channel(
            "r1", "discord-main", metadata={discord_channel.recipient_key: "999"}
        )
        content = MediaContent(
            url="data:text/plain;charset=utf-8,caf%C3%A9%20au%20lait",
            mime_type="text/plain",
            filename="note.txt",
        )
        sent = await kit.send_event("r1", "app", content, participant_id="u1")
        stored = await kit.store.get_event(sent.id)
        await kit.close()
        assert stored is not None
        assert stored.delivery_results == {}
        file = channel.send.call_args.kwargs["file"]
        assert (file.filename, file.fp.read()) == ("note.txt", "café au lait".encode())

    @pytest.mark.parametrize(
        ("url", "mime_type", "name"),
        [
            ("data:,caf%C3%A9", "image/jpeg", "attachment.jpeg"),
            ("data:;base64,QUJD", "application/pdf", "attachment.pdf"),
            ("data:text/plain,caf%C3%A9", "image/jpeg", "attachment.plain"),
            ("data:,caf%C3%A9", "", "attachment.png"),
            ("data:image;base64,QUJD", "image/jpeg", "attachment.bin"),
        ],
        ids=[
            "the-media-s-type",
            "the-media-s-type-base64",
            "the-uri-s-own-type",
            "neither",
            "a-type-without-a-subtype",
        ],
    )
    async def test_a_data_uri_s_file_is_named_from_its_media_type(
        self, url: str, mime_type: str, name: str
    ) -> None:
        """A ``data:`` URI's file without a name is ``attachment.<subtype>``:
        the subtype of the URI's own media type, else of the media's
        ``mime_type``, else of ``image/png``, as Messenger names it;
        ``bin`` for a type without a subtype. A URI that declared no type
        was named ``attachment.bin``."""
        channel = _make_channel_mock()
        provider = DiscordBotProvider(_make_source(channel=channel))

        result = await provider.send(
            _make_event(MediaContent(url=url, mime_type=mime_type)), to="999"
        )

        assert result.success
        assert _sent(channel) == [{"file": name}]

    async def test_reply_sets_reference(self) -> None:
        source = _make_source()
        provider = DiscordBotProvider(source)
        await provider.send(_make_event(TextContent(body="re"), thread_id="888"), to="999")
        _, kwargs = source.client.get_channel.return_value.send.call_args
        assert kwargs["reference"].message_id == 888

    @pytest.mark.parametrize(
        "thread_id", ["abc", "-5", "+5", " 12", "1_2", "\u0661\u0662", str(2**64), "12.0"]
    )
    async def test_thread_not_a_snowflake_sends_without_reply(self, thread_id: str) -> None:
        """A thread that is not a Discord message id is no reply: the message
        is sent on its own, where ``int()`` raised or read ``"+5"`` as 5."""
        source = _make_source()
        provider = DiscordBotProvider(source)
        event = _make_event(TextContent(body="re"), thread_id=thread_id)
        result = await provider.send(event, to="999")
        assert result.success
        _, kwargs = source.client.get_channel.return_value.send.call_args
        assert "reference" not in kwargs

    @pytest.mark.parametrize("kind", [discord.ForumChannel, discord.CategoryChannel])
    async def test_channel_not_messageable(self, kind: type) -> None:
        """A channel that takes no message (a forum, a category) is a failed
        send, where reaching for its ``send`` raised ``AttributeError``."""
        channel = MagicMock(spec=kind)
        channel.id = 999
        source = _make_source(channel=channel)
        provider = DiscordBotProvider(source)
        result = await provider.send(_make_event(TextContent(body="hi")), to="999")
        assert not result.success
        assert result.error == "channel_not_messageable"
        assert result.metadata == {"retryable": False}

    async def test_not_connected_guard(self) -> None:
        source = _make_source(connected=False)
        provider = DiscordBotProvider(source)
        result = await provider.send(_make_event(TextContent(body="hi")), to="999")
        assert not result.success
        assert result.error == "discord_not_connected"

    @pytest.mark.parametrize(
        ("status", "error_class"), [(404, discord.NotFound), (403, discord.Forbidden)]
    )
    async def test_channel_not_found(self, status: int, error_class: type) -> None:
        """A channel the bot cannot read is a failed send, not an exception."""
        source = _make_source()
        source.client.get_channel = MagicMock(return_value=None)
        source.client.fetch_channel = AsyncMock(
            side_effect=error_class(_response(status), {"message": "Unknown", "code": 10003})
        )
        provider = DiscordBotProvider(source)
        result = await provider.send(_make_event(TextContent(body="hi")), to="999")
        assert not result.success
        assert result.error == "channel_not_found"
        assert result.metadata == {"retryable": False}

    @pytest.mark.parametrize(("status", "retryable"), [(400, False), (500, True), (503, True)])
    @pytest.mark.parametrize("step", ["lookup", "post"])
    async def test_a_request_discord_refused_is_a_failed_send(
        self, status: int, retryable: bool, step: str
    ) -> None:
        """Discord's refusal is a failed send with its text, declared
        retryable by its status: a server error may pass on a retry, a
        refusal of the request itself is final (RMK-2404)."""
        source = _make_source()
        refusal = discord.HTTPException(_response(status), "Refused")
        if step == "lookup":
            source.client.get_channel = MagicMock(return_value=None)
            source.client.fetch_channel = AsyncMock(side_effect=refusal)
        else:
            source.client.get_channel.return_value.send = AsyncMock(side_effect=refusal)
        provider = DiscordBotProvider(source)
        result = await provider.send(_make_event(TextContent(body="hi")), to="999")
        assert not result.success
        assert result.error == str(refusal)
        assert result.metadata == {"retryable": retryable}

    @pytest.mark.parametrize(
        ("failure", "error"),
        [
            (
                lambda: aiohttp.ClientConnectorError(
                    ConnectionKey("127.0.0.1", 1, False, True, None, None, None),
                    OSError(111, "Connect call failed ('127.0.0.1', 1)"),
                ),
                "Cannot connect to host 127.0.0.1:1 ssl:default "
                "[Connect call failed ('127.0.0.1', 1)]",
            ),
            (lambda: aiohttp.ServerDisconnectedError(), "Server disconnected"),
            (lambda: TimeoutError(), "TimeoutError"),
        ],
    )
    @pytest.mark.parametrize("step", ["lookup", "post"])
    async def test_transport_failure_is_a_failed_send(
        self, failure: Any, error: str, step: str
    ) -> None:
        """A request that never got Discord's answer is a failed send with
        the error's text (its class's name where it has none), where
        aiohttp's exception left ``send``."""
        source = _make_source()
        if step == "lookup":
            source.client.get_channel = MagicMock(return_value=None)
            source.client.fetch_channel = AsyncMock(side_effect=failure())
        else:
            source.client.get_channel.return_value.send = AsyncMock(side_effect=failure())
        provider = DiscordBotProvider(source)
        result = await provider.send(_make_event(TextContent(body="hi")), to="999")
        assert not result.success
        assert result.error == error
        assert "retryable" not in result.metadata

    @pytest.mark.parametrize("in_composite", [False, True])
    @pytest.mark.parametrize(
        "payload",
        [
            "QUJD!!MTIz",  # outside the alphabet: was uploaded, the "!!" skipped
            "QU=JD",  # padding inside: was uploaded cut at it
            "",  # was uploaded as an empty file
            "QUJDM",  # a length no padding completes
        ],
    )
    async def test_data_uri_that_does_not_decode_is_invalid_media(
        self, payload: str, in_composite: bool
    ) -> None:
        """A ``data:`` URI whose payload does not decode, as every provider
        reads one, is refused before Discord is asked; a composite's part
        alike, after a media that decodes, in a composite of its own
        included, before any part is sent."""
        source = _make_source()
        provider = DiscordBotProvider(source)
        media = MediaContent(url=f"data:image/png;base64,{payload}", mime_type="image/png")
        nested = CompositeContent(parts=[media])
        decodes = MediaContent(url=PNG_URI, mime_type="image/png")
        content: EventContent = (
            CompositeContent(parts=[TextContent(body="Here it is"), decodes, nested])
            if in_composite
            else media
        )
        result = await provider.send(_make_event(content), to="999")
        assert not result.success
        assert result.error == "invalid_media"
        assert result.metadata == {"retryable": False}
        source.client.get_channel.assert_not_called()
        source.client.fetch_channel.assert_not_called()

    @pytest.mark.parametrize(
        "to", ["", "abc", "-5", "+5", " 12", "1_2", "\u0661\u0662", str(2**64), "12.0"]
    )
    async def test_recipient_not_a_snowflake(self, to: str) -> None:
        """A recipient that is not a Discord id (ASCII digits, 64 bits) is
        refused before Discord is asked."""
        source = _make_source()
        provider = DiscordBotProvider(source)
        result = await provider.send(_make_event(TextContent(body="hi")), to=to)
        assert not result.success
        assert result.error == "invalid_recipient"
        assert result.metadata == {"retryable": False}
        source.client.get_channel.assert_not_called()
        source.client.fetch_channel.assert_not_called()

    @pytest.mark.parametrize("to", [str(2**64 - 1), 1250000000000000003])
    async def test_snowflake_is_a_recipient(self, to: Any) -> None:
        """The largest id is one, and so is an id a binding holds as an
        integer, which the channel hands as it is."""
        source = _make_source()
        provider = DiscordBotProvider(source)
        result = await provider.send(_make_event(TextContent(body="hi")), to=to)
        assert result.success
        source.client.get_channel.assert_called_once_with(int(to))

    async def test_send_reaction(self) -> None:
        source = _make_source()
        provider = DiscordBotProvider(source)
        await provider.send_reaction("999", "123", "🔥")
        channel = source.client.get_channel.return_value
        channel.fetch_message.assert_awaited_once_with(123)
        channel.fetch_message.return_value.add_reaction.assert_awaited_once_with("🔥")

    @pytest.mark.parametrize("kind", [discord.ForumChannel, discord.CategoryChannel])
    async def test_send_reaction_to_a_channel_not_messageable(self, kind: type) -> None:
        """A channel that takes no message holds none to react to: the
        reaction is dropped quietly, as for a channel the bot cannot find."""
        source = _make_source()
        source.client.get_channel.return_value = MagicMock(spec=kind)
        provider = DiscordBotProvider(source)
        assert await provider.send_reaction("999", "123", "🔥") is None

    @pytest.mark.parametrize(
        "bad", ["", "abc", "-5", "+5", " 12", "1_2", "\u0661\u0662", str(2**64)]
    )
    @pytest.mark.parametrize("which", ["channel_id", "message_id"])
    async def test_send_reaction_id_not_a_snowflake(self, which: str, bad: str) -> None:
        """A reaction's ids are read as a recipient is: an id that is not a
        Discord id raises ``ValueError`` before Discord is asked."""
        source = _make_source()
        provider = DiscordBotProvider(source)
        ids = {"channel_id": "999", "message_id": "123", which: bad}
        with pytest.raises(ValueError, match="not a Discord id"):
            await provider.send_reaction(ids["channel_id"], ids["message_id"], "🔥")
        source.client.get_channel.assert_not_called()
        source.client.get_channel.return_value.fetch_message.assert_not_called()


class TestDiscordReactions:
    @pytest.mark.parametrize("action", ["add", "remove"])
    async def test_the_bot_s_own_reaction_is_not_handed_on(self, action: str) -> None:
        """The bot's own reactions are dropped as its own messages are; a
        member's reaction reaches ``on_event``."""
        seen: list[dict[str, str]] = []
        source = DiscordGatewaySource(
            DiscordConfig(bot_token="t"), channel_id="discord-main", on_event=seen.append
        )
        payload = SimpleNamespace(emoji="🔥", message_id=7, channel_id=9)
        await source._dispatch_reaction(action, SimpleNamespace(user_id=42, **vars(payload)), 42)
        await source._dispatch_reaction(action, SimpleNamespace(user_id=5, **vars(payload)), 42)
        assert seen == [
            {
                "action": action,
                "emoji": "🔥",
                "user_id": "5",
                "message_id": "7",
                "channel_id": "9",
            }
        ]


# =============================================================================
# Inbound pipeline integration
# =============================================================================


class TestDiscordInboundIntegration:
    async def test_parsed_message_flows_through_pipeline(self) -> None:
        kit = RoomKit()
        kit.register_channel(DiscordChannel("discord-main", provider=MockDiscordProvider()))
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "discord-main")

        inbound: InboundMessage = parse_discord_message(
            _make_message(content="ping"), "discord-main", bot_user_id=1
        )  # type: ignore[assignment]
        result = await kit.process_inbound(inbound)

        assert not result.blocked
        assert result.event is not None
        assert result.event.content.body == "ping"
        assert result.event.source.channel_type == ChannelType.DISCORD
