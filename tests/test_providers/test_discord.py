"""Tests for the Discord bot provider and gateway source."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx2
import pytest

from roomkit import AIChannel, ChannelCategory
from roomkit.channels import DiscordChannel
from roomkit.core.framework import RoomKit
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
from roomkit.providers.ai import MockAIProvider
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
from tests.test_providers.discord_wire import CHAT, DiscordWire
from tests.test_providers.sms_wire import SMSWire
from tests.test_providers.sms_wire import requires_sms as requires_native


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


def _make_event(content: Any, **channel_data: Any) -> RoomEvent:
    return RoomEvent(
        room_id="r1",
        source=EventSource(channel_id="discord-main", channel_type=ChannelType.DISCORD),
        content=content,
        channel_data=ChannelData(**channel_data) if channel_data else ChannelData(),
    )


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


@requires_native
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

    def test_application_messages_retain_non_string_names(self) -> None:
        message = _make_message()
        message.author.display_name = None
        message.author.name = 42
        message.channel.name = 75
        for parsed in (
            parse_discord_message(message, "discord-main"),
            default_message_parser("discord-main")(message, None),
        ):
            assert parsed is not None
            assert parsed.metadata["author_name"] == 42
            assert parsed.metadata["channel_name"] == 75

    def test_default_parser_binds_channel(self) -> None:
        parser = default_message_parser("discord-main", ignore_bots=True)
        msg = parser(_make_message(), 1)
        assert msg is not None
        assert msg.channel_id == "discord-main"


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


@requires_native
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


async def test_optional_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "roomkit_providers", None)
    monkeypatch.setitem(sys.modules, "roomkit_providers.discord.bot", None)
    source = DiscordGatewaySource(DiscordConfig(bot_token="private"))
    provider = DiscordBotProvider(source)
    assert source.client is None
    assert source.name == "discord:discord"
    assert (await source.healthcheck()).status == SourceStatus.STOPPED
    with pytest.raises(ImportError, match="roomkit-providers>=0.32.0") as exc:
        await source.start(AsyncMock())
    assert "private" not in str(exc.value)
    with pytest.raises(ImportError, match="roomkit-providers"):
        parse_discord_message(_make_message(), "main")
    await provider.close()
    await source.stop()


@pytest.fixture
async def live(sms_wire: SMSWire) -> AsyncIterator[DiscordWire]:
    wire = DiscordWire(sms_wire)
    sms_wire.reply({"id": "555"})
    async with wire.running():
        yield wire


@requires_native
async def test_delivery(live: DiscordWire) -> None:
    result = await live.bot.send(_make_event(TextContent(body="hello"), thread_id="123"), CHAT)
    assert result.success and result.provider_message_id == "555"
    [request] = live.rest.requests
    data = json.loads(request.content)
    assert data["content"] == "hello"
    assert data["message_reference"]["message_id"] in (123, "123")


@requires_native
async def test_gateway_lifecycle_and_custom_reader(sms_wire: SMSWire) -> None:
    reactions: asyncio.Queue[dict[str, str]] = asyncio.Queue()

    def parse(message: Any, bot_id: int | None) -> InboundMessage | None:
        assert bot_id == 42
        return parse_discord_message(message, "support", bot_user_id=bot_id)

    wire = DiscordWire(sms_wire, channel_id="support", on_event=reactions.put, parser=parse)
    assert wire.source.client is None
    async with wire.running():
        assert wire.source.client is not None
        assert wire.source.status == SourceStatus.CONNECTED
        await wire.message("hello")
        message = await asyncio.wait_for(wire.received.get(), 3)
        assert message.content.body == "hello" and message.channel_id == "support"
        assert (await wire.source.healthcheck()).messages_received == 1
        for action in ("ADD", "REMOVE"):
            for user in ("42", "5"):
                await wire.dispatch(
                    f"MESSAGE_REACTION_{action}",
                    user_id=user,
                    message_id="123",
                    channel_id=CHAT,
                    emoji={"id": None, "name": "🔥"},
                )
            seen = await asyncio.wait_for(reactions.get(), 3)
            assert seen["user_id"] == "5" and seen["emoji"] == "🔥"
            assert seen["action"] == action.lower()
    assert wire.source.client is None
    assert wire.source.status == SourceStatus.STOPPED
    assert (await wire.source.healthcheck()).status == SourceStatus.STOPPED


@requires_native
async def test_disconnected_guard(sms_wire: SMSWire) -> None:
    wire = DiscordWire(sms_wire)
    result = await wire.bot.send(_make_event(TextContent(body="hi")), CHAT)
    assert not result.success and result.error == "discord_not_connected"
    await wire.bot.close()


@requires_native
@pytest.mark.parametrize("to", ["", "abc", "-5", "+5", " 12", "1_2", "١٢", str(2**64), "12.0"])
async def test_bad_ids_never_reach_the_server(live: DiscordWire, to: str) -> None:
    result = await live.bot.send(_make_event(TextContent(body="hi")), to)
    assert (result.success, result.error, result.metadata) == (
        False,
        "invalid_recipient",
        {"retryable": False},
    )
    for channel, message in [(to, "123"), (CHAT, to)]:
        with pytest.raises(ValueError, match="not a Discord id"):
            await live.bot.send_reaction(channel, message, "🔥")
    assert not live.rest.requests


@requires_native
@pytest.mark.parametrize("channel", ["998", "997"])
async def test_non_messageable_channels(live: DiscordWire, channel: str) -> None:
    result = await live.bot.send(_make_event(TextContent(body="hi")), channel)
    assert result.error == "channel_not_messageable" and result.metadata == {"retryable": False}
    await live.bot.send_reaction(channel, "123", "👍")
    assert not live.rest.requests


@requires_native
async def test_bot_reacts(live: DiscordWire) -> None:
    live.rest.reply(
        {"id": "123", "channel_id": CHAT, "type": 0, "author": {"id": "77", "username": "alice"}}
    )
    await live.bot.send_reaction(CHAT, "123", "🔥")
    assert [r.method for r in live.rest.requests] == ["GET", "PUT"]
    assert live.rest.requests[-1].url.path.endswith("/reactions/🔥/@me")


@requires_native
@pytest.mark.parametrize(
    ("invalid", "error"),
    [
        (TextContent(body=""), "empty_message"),
        (
            MediaContent(url="https://example.org/" + "x" * 2000, mime_type="image/png"),
            "media_url_too_long",
        ),
        (MediaContent(url="data:image/png;base64,%%%", mime_type="image/png"), "invalid_media"),
    ],
)
async def test_invalid_content(live: DiscordWire, invalid: EventContent, error: str) -> None:
    for content in (invalid, CompositeContent(parts=[invalid])):
        result = await live.bot.send(_make_event(content), CHAT)
        assert not result.success and result.error == error
        assert result.metadata == {"retryable": False}
    if error != "empty_message":
        mixed = CompositeContent(
            parts=[TextContent(body="first"), CompositeContent(parts=[invalid])]
        )
        assert (await live.bot.send(_make_event(mixed), CHAT)).error == error
    assert not live.rest.requests


@requires_native
async def test_first_message_takes_the_reply(live: DiscordWire) -> None:
    url = "https://example.org/photo"
    parts = [
        TextContent(body="hi"),
        RichContent(body="**bold**"),
        MediaContent(url=url, mime_type="image/png", caption="a" * 2000),
    ]
    event = _make_event(CompositeContent(parts=parts), thread_id="987")
    event.metadata["local"] = object()
    live.rest.reply([{"id": "101"}, {"id": "102"}, {"id": "103"}])
    result = await live.bot.send(event, CHAT)
    assert result.success and result.provider_message_id == "101"
    first, second, third = [json.loads(r.content) for r in live.rest.requests]
    assert first["content"] == "hi" and str(first["message_reference"]["message_id"]) == "987"
    assert not second.get("message_reference") and not third.get("message_reference")
    assert second["embeds"][0]["description"] == "**bold**"
    assert len(third["content"]) == 2000 and third["content"].endswith("...\n" + url)
    assert "local" in event.metadata


@requires_native
@pytest.mark.parametrize(
    ("url", "mime_type", "name"),
    [
        ("data:,caf%C3%A9", "image/jpeg", "attachment.jpeg"),
        ("data:;base64,QUJD", "application/pdf", "attachment.pdf"),
        ("data:text/plain,caf%C3%A9", "image/jpeg", "attachment.plain"),
        ("data:,caf%C3%A9", "", "attachment.png"),
        ("data:image;base64,QUJD", "image/jpeg", "attachment.bin"),
    ],
)
async def test_upload(live: DiscordWire, url: str, mime_type: str, name: str) -> None:
    result = await live.bot.send(_make_event(MediaContent(url=url, mime_type=mime_type)), CHAT)
    assert result.success
    [request] = live.rest.requests
    assert name.encode() in request.content
    assert (b"ABC" if "base64" in url else "café".encode()) in request.content


@requires_native
async def test_no_retry_after_a_partial_delivery(live: DiscordWire) -> None:
    answers = iter(
        [
            httpx2.Response(200, json={"id": "7"}),
            httpx2.Response(503, json={"message": "Service unavailable"}),
        ]
    )
    live.rest.handler = lambda request: next(answers)
    event = _make_event(
        CompositeContent(parts=[TextContent(body=x) for x in ("first", "second", "last")])
    )
    result = await live.bot.send(event, CHAT)
    assert not result.success and result.metadata["retryable"] is False
    assert len(live.rest.requests) == 2
    assert result.provider_message_id == "7"
    assert result.metadata["sent_message_ids"] == ["7"]


@requires_native
async def test_room_receives_and_answers_a_gateway_message(sms_wire: SMSWire) -> None:
    kit = RoomKit()
    wire = DiscordWire(sms_wire)
    connected = asyncio.Event()
    delivered = asyncio.Event()

    @kit.on("source_connected")
    async def ready(event: Any) -> None:
        connected.set()

    def capture(request: httpx2.Request) -> httpx2.Response:
        delivered.set()
        return httpx2.Response(200, json={"id": "12345"})

    sms_wire.handler = capture
    async with wire.listening():
        try:
            kit.register_channel(DiscordChannel("discord", provider=wire.bot))
            kit.register_channel(AIChannel("agent", provider=MockAIProvider(["Hello back"])))
            await kit.create_room(room_id="support")
            await kit.attach_channel("support", "discord", metadata={"discord_channel_id": CHAT})
            await kit.attach_channel("support", "agent", category=ChannelCategory.INTELLIGENCE)
            await kit.attach_source("discord", wire.source, auto_restart=False)
            await asyncio.wait_for(connected.wait(), 4)
            await wire.message("hello")
            await asyncio.wait_for(delivered.wait(), 4)
        finally:
            await kit.close()
    [posted] = sms_wire.requests
    assert posted.url.path.endswith(f"/channels/{CHAT}/messages")
    assert json.loads(posted.content)["content"] == "Hello back"
    assert wire.source.client is None


@requires_native
@pytest.mark.parametrize("status", [403, 404])
async def test_missing_channel(live: DiscordWire, status: int) -> None:
    live.rest.reply({"message": "Unknown Channel", "code": 10003}, status_code=status)
    result = await live.bot.send(_make_event(TextContent(body="text")), str(2**64 - 1))
    assert result.error == "channel_not_found" and result.metadata == {"retryable": False}
    assert [r.method for r in live.rest.requests] == ["GET"]


@requires_native
async def test_permanent_failure_and_invalid_reply(live: DiscordWire) -> None:
    live.rest.reply({"message": "Missing Permissions", "code": 50013}, status_code=403)
    result = await live.bot.send(_make_event(TextContent(body="hi"), thread_id="invalid"), CHAT)
    assert not result.success and result.metadata == {"retryable": False}
    [request] = live.rest.requests
    assert not json.loads(request.content).get("message_reference")
