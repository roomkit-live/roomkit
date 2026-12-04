"""Discord bot provider backed by a shared gateway source.

Does not import ``discord`` at module load — the gateway client is owned by
the paired :class:`~roomkit.sources.discord.DiscordGatewaySource`, so importing
this module never requires the optional dependency. ``discord`` is imported
lazily only where its types are needed (embeds, file uploads, replies).
"""

from __future__ import annotations

import base64
import binascii
import io
import logging
import time
from typing import TYPE_CHECKING, Any

from roomkit.core._max_length import _cut
from roomkit.models.delivery import ProviderResult
from roomkit.models.event import MediaContent, RichContent, RoomEvent
from roomkit.providers.discord.base import DiscordProvider
from roomkit.providers.utils import exception_text, extract_event_text
from roomkit.sources.base import SourceStatus
from roomkit.telemetry.noop import NoopTelemetryProvider

if TYPE_CHECKING:
    from roomkit.sources.discord import DiscordGatewaySource

logger = logging.getLogger("roomkit.providers.discord")

_CONTENT_LIMIT = 2000
"""The most characters Discord takes in a message's content."""


class DiscordBotProvider(DiscordProvider):
    """Outbound Discord delivery via a shared gateway source.

    The provider delegates every send to the ``discord.Client`` owned by the
    paired :class:`~roomkit.sources.discord.DiscordGatewaySource`. It does
    **not** manage the client lifecycle — that stays with the source.
    """

    def __init__(self, source: DiscordGatewaySource) -> None:
        self._source = source
        self._telemetry: Any = None

    @property
    def name(self) -> str:
        return "discord"

    async def send(self, event: RoomEvent, to: str) -> ProviderResult:
        """Send ``event`` to Discord channel ``to`` (a channel snowflake).

        A send Discord cannot take is a failed result: ``invalid_recipient``
        for a ``to`` that is no Discord id, ``channel_not_found`` for a
        channel the bot cannot read, ``channel_not_messageable`` for one that
        takes no message (a forum, a category), ``invalid_media`` for a
        ``data:`` URI that does not decode, ``media_url_too_long`` for a
        media URL that alone passes the 2000 characters of a message's
        content, Discord's error for another refusal, and the error's text
        for a request that got no answer.
        A ``channel_data.thread_id`` that is no Discord id is no reply: the
        message is sent on its own.
        """
        client = self._connected_client()
        if client is None:
            return ProviderResult(success=False, error="discord_not_connected")
        # A binding that holds its recipient as an integer, stored without
        # the attach that writes it as a string, hands it as it is.
        channel_id = _snowflake(str(to))
        if channel_id is None:
            return ProviderResult(success=False, error="invalid_recipient")
        if _undecodable_media(event.content):
            return ProviderResult(success=False, error="invalid_media")
        if _url_past_content(event.content):
            return ProviderResult(success=False, error="media_url_too_long")
        import aiohttp
        import discord

        unanswered = (aiohttp.ClientError, TimeoutError)
        try:
            channel = await self._channel(client, channel_id)
        except (discord.NotFound, discord.Forbidden):
            channel = None
        except (discord.DiscordException, *unanswered) as exc:
            logger.warning("Discord channel lookup failed: %s", exc)
            return ProviderResult(success=False, error=exception_text(exc))
        if channel is None:
            return ProviderResult(success=False, error="channel_not_found")
        if not isinstance(channel, discord.abc.Messageable):
            return ProviderResult(success=False, error="channel_not_messageable")

        kwargs = self._build_kwargs(event)
        if kwargs is None:
            return ProviderResult(success=False, error="empty_message")
        self._apply_reference(kwargs, event, channel)

        t0 = time.monotonic()
        try:
            sent = await channel.send(**kwargs)
        except (discord.DiscordException, *unanswered) as exc:
            logger.warning("Discord send failed: %s", exc)
            return ProviderResult(success=False, error=exception_text(exc))
        self._record_send_ms((time.monotonic() - t0) * 1000)
        return ProviderResult(success=True, provider_message_id=str(sent.id))

    async def send_reaction(self, channel_id: str, message_id: str, emoji: str) -> None:
        """React with ``emoji`` to message ``message_id`` of channel
        ``channel_id``; an id that is no Discord id raises ``ValueError``
        before Discord is asked. A channel the bot cannot find, or one that
        takes no message (a forum, a category), drops the reaction."""
        channel_snowflake = _discord_id(channel_id)
        message_snowflake = _discord_id(message_id)
        client = self._connected_client()
        if client is None:
            return
        import discord

        channel = await self._channel(client, channel_snowflake)
        if channel is None or not isinstance(channel, discord.abc.Messageable):
            return
        message = await channel.fetch_message(message_snowflake)
        await message.add_reaction(emoji)

    # -- internals ----------------------------------------------------------

    def _connected_client(self) -> Any:
        """Return the live gateway client, or None when not yet connected."""
        client = self._source.client
        if client is None or self._source.status != SourceStatus.CONNECTED:
            return None
        return client

    @staticmethod
    async def _channel(client: Any, channel_id: int) -> Any:
        """Resolve a channel from the gateway cache, else fetch it over REST."""
        return client.get_channel(channel_id) or await client.fetch_channel(channel_id)

    def _build_kwargs(self, event: RoomEvent) -> dict[str, Any] | None:
        """Map ``event.content`` to ``channel.send`` keyword arguments.

        Returns ``None`` when the event carries no sendable content.
        """
        content = event.content
        if isinstance(content, RichContent):
            return self._embed_kwargs(content)
        if isinstance(content, MediaContent):
            return self._media_kwargs(content)
        text = extract_event_text(event)
        return {"content": text} if text else None

    @staticmethod
    def _embed_kwargs(content: RichContent) -> dict[str, Any]:
        import discord

        body = content.plain_text or content.body
        return {"embed": discord.Embed(description=body)}

    @staticmethod
    def _media_kwargs(content: MediaContent) -> dict[str, Any]:
        """Send media: http(s) URLs ride in content (Discord auto-embeds),
        after the caption cut to what the URL leaves of it; ``data:`` URIs
        are decoded and uploaded as a file."""
        file = (
            _decode_data_uri(content.url, content.filename)
            if content.url.startswith("data:")
            else None
        )
        if file is not None:
            kwargs: dict[str, Any] = {"file": file}
            if content.caption:
                kwargs["content"] = content.caption
            return kwargs
        caption = _fitted_caption(content.caption, content.url) if content.caption else ""
        body = f"{caption}\n{content.url}" if caption else content.url
        return {"content": body}

    @staticmethod
    def _apply_reference(kwargs: dict[str, Any], event: RoomEvent, channel: Any) -> None:
        """Reply to ``channel_data.thread_id`` (a message snowflake) when set."""
        thread_id = event.channel_data.thread_id if event.channel_data else None
        message_id = _snowflake(str(thread_id)) if thread_id else None
        if message_id is None:
            return
        import discord

        kwargs["reference"] = discord.MessageReference(
            message_id=message_id,
            channel_id=channel.id,
            fail_if_not_exists=False,
        )

    def _record_send_ms(self, send_ms: float) -> None:
        tel = self._telemetry or NoopTelemetryProvider()
        tel.record_metric(
            "roomkit.delivery.send_ms",
            send_ms,
            unit="ms",
            attributes={"provider": "DiscordBotProvider"},
        )


def _snowflake(text: str) -> int | None:
    """The Discord id *text* writes: ASCII digits whose value fits in 64
    bits, as Discord's ids do; None for anything else (a sign, a blank, a
    separator, another script's digits), which Python's ``int`` would read."""
    if not (text.isascii() and text.isdigit()):
        return None
    value = int(text)
    return value if value < 2**64 else None


def _discord_id(value: str) -> int:
    """The Discord id *value* writes, read as :func:`_snowflake` reads it.

    Raises:
        ValueError: *value* is no Discord id.
    """
    snowflake = _snowflake(str(value))
    if snowflake is None:
        raise ValueError(f"not a Discord id: {value!r}")
    return snowflake


def _data_uri_bytes(uri: str) -> bytes | None:
    """The bytes a ``data:<mime>;base64,<payload>`` URI holds, or None
    when its payload does not decode."""
    _, _, payload = uri.partition(",")
    try:
        return base64.b64decode(payload)
    except (binascii.Error, ValueError):
        return None


def _undecodable_media(content: Any) -> bool:
    """Whether *content* is media whose ``data:`` URI does not decode."""
    if not isinstance(content, MediaContent) or not content.url.startswith("data:"):
        return False
    return _data_uri_bytes(content.url) is None


def _url_past_content(content: Any) -> bool:
    """Whether *content* is media sent by a URL that alone passes the
    characters a message's content takes (a ``data:`` URI is uploaded)."""
    if not isinstance(content, MediaContent) or content.url.startswith("data:"):
        return False
    return len(content.url) > _CONTENT_LIMIT


def _fitted_caption(caption: str, url: str) -> str:
    """*caption* cut by RFC §6.6's rule to what *url* and the newline before
    it leave of a message's content; empty where they leave nothing."""
    room = _CONTENT_LIMIT - len(url) - 1
    return _cut(caption, room) if room > 0 else ""


def _decode_data_uri(uri: str, filename: str | None) -> Any:
    """Decode a ``data:<mime>;base64,<payload>`` URI into a ``discord.File``."""
    import discord

    raw = _data_uri_bytes(uri)
    if raw is None:
        logger.debug("Failed to decode data URI for Discord upload")
        return None
    name = filename or _default_filename(uri.partition(",")[0])
    return discord.File(io.BytesIO(raw), filename=name)


def _default_filename(header: str) -> str:
    """Derive a filename from a data-URI header (``data:image/png;base64``)."""
    mime = header[5:].split(";", 1)[0] if header.startswith("data:") else ""
    ext = mime.split("/", 1)[1] if "/" in mime else "bin"
    return f"attachment.{ext}"
