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
from roomkit.models.event import (
    CompositeContent,
    EventContent,
    MediaContent,
    RichContent,
    RoomEvent,
)
from roomkit.providers.discord.base import DiscordProvider
from roomkit.providers.http_errors import final_refusal, partly_sent, refused_with_status
from roomkit.providers.utils import exception_text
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

        A text is a message's content, a rich text its embed, a media its
        file or its URL after its caption; a composite is sent part by
        part, a message each, in order. The result names the first message;
        a message Discord refuses ends the send with its failure. A reply
        (``channel_data.thread_id``) is the first message's.

        A send Discord cannot take is a failed result: ``invalid_recipient``
        for a ``to`` that is no Discord id, ``channel_not_found`` for a
        channel the bot cannot read, ``channel_not_messageable`` for one that
        takes no message (a forum, a category), ``invalid_media`` for a
        ``data:`` URI that does not decode, ``media_url_too_long`` for a
        media URL that alone passes the 2000 characters of a message's
        content (a composite's media alike, before any of its parts is
        sent), Discord's error for another refusal, and the error's text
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
            return final_refusal("invalid_recipient", result_cls=ProviderResult)
        media = _media_in(event.content)
        if any(_undecodable_media(item) for item in media):
            return final_refusal("invalid_media", result_cls=ProviderResult)
        if any(_url_past_content(item) for item in media):
            return final_refusal("media_url_too_long", result_cls=ProviderResult)
        import aiohttp
        import discord

        unanswered = (aiohttp.ClientError, TimeoutError)
        try:
            channel = await self._channel(client, channel_id)
        except (discord.NotFound, discord.Forbidden):
            channel = None
        except (discord.DiscordException, *unanswered) as exc:
            logger.warning("Discord channel lookup failed: %s", exc)
            return _failed(exc, discord)
        if channel is None:
            return final_refusal("channel_not_found", result_cls=ProviderResult)
        if not isinstance(channel, discord.abc.Messageable):
            return final_refusal("channel_not_messageable", result_cls=ProviderResult)

        messages = self._messages_of(event.content)
        if not messages:
            return final_refusal("empty_message", result_cls=ProviderResult)
        self._apply_reference(messages[0], event, channel)
        return await self._send_all(channel, messages)

    async def _send_all(self, channel: Any, messages: list[dict[str, Any]]) -> ProviderResult:
        """Send each of *messages* (``channel.send`` keyword arguments) to
        *channel*, in order; the first Discord refuses ends the send, final
        once a message went out. The result names the first message."""
        import aiohttp
        import discord

        sent: list[ProviderResult] = []
        for kwargs in messages:
            t0 = time.monotonic()
            try:
                message = await channel.send(**kwargs)
            except (discord.DiscordException, aiohttp.ClientError, TimeoutError) as exc:
                logger.warning("Discord send failed: %s", exc)
                return partly_sent(_failed(exc, discord), sent)
            self._record_send_ms((time.monotonic() - t0) * 1000)
            sent.append(ProviderResult(success=True, provider_message_id=str(message.id)))
        # send() hands at least one message.
        return sent[0]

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

    def _messages_of(self, content: EventContent) -> list[dict[str, Any]]:
        """The messages *content* is sent as, each the keyword arguments of a
        ``channel.send``, in order: a composite's parts one by one, a
        composite's own included; none for a content with nothing to send."""
        if isinstance(content, CompositeContent):
            return [message for part in content.parts for message in self._messages_of(part)]
        if isinstance(content, RichContent):
            return [self._embed_kwargs(content)]
        if isinstance(content, MediaContent):
            return [self._media_kwargs(content)]
        # The body a text, a system message or a template carries, as
        # extract_event_text reads an event's: any other content has none.
        body = getattr(content, "body", None)
        return [{"content": body}] if isinstance(body, str) and body else []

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


def _failed(exc: BaseException, discord: Any) -> ProviderResult:
    """The send *exc* failed, with the error's text: declared retryable by
    the HTTP status where Discord answered (``discord.HTTPException``), and
    undeclared where no answer came."""
    if isinstance(exc, discord.HTTPException):
        return refused_with_status(exc.status, exception_text(exc), result_cls=ProviderResult)
    return ProviderResult(success=False, error=exception_text(exc))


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


def _media_in(content: EventContent) -> list[MediaContent]:
    """The media *content* sends: itself, or a composite's, its own
    composites' included."""
    if isinstance(content, CompositeContent):
        return [media for part in content.parts for media in _media_in(part)]
    return [content] if isinstance(content, MediaContent) else []


def _undecodable_media(media: MediaContent) -> bool:
    """Whether *media* is sent by a ``data:`` URI that does not decode."""
    return media.url.startswith("data:") and _data_uri_bytes(media.url) is None


def _url_past_content(media: MediaContent) -> bool:
    """Whether *media* is sent by a URL that alone passes the characters a
    message's content takes (a ``data:`` URI is uploaded)."""
    return not media.url.startswith("data:") and len(media.url) > _CONTENT_LIMIT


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
