"""WhatsApp Personal provider backed by a neonize source.

Does not import neonize directly — accesses the client through the shared
``WhatsAppPersonalSourceProvider`` instance, so importing this module never
requires the optional dependency.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from roomkit._media import is_data_uri, is_link, lowercase_scheme
from roomkit.models.delivery import ProviderResult
from roomkit.models.event import (
    AudioContent,
    CompositeContent,
    LocationContent,
    MediaContent,
    RoomEvent,
    TextContent,
    VideoContent,
)
from roomkit.providers.http_errors import final_refusal, partly_sent
from roomkit.providers.utils import parse_data_uri
from roomkit.providers.whatsapp.base import WhatsAppProvider
from roomkit.sources.base import SourceStatus

if TYPE_CHECKING:
    from roomkit.sources.neonize import WhatsAppPersonalSourceProvider

logger = logging.getLogger("roomkit.providers.whatsapp.personal")


def _build_jid_str(phone: str) -> str:
    """Convert a phone number to a WhatsApp JID string.

    Strips a leading ``+`` and appends ``@s.whatsapp.net`` when no domain
    is present.
    """
    phone = phone.lstrip("+")
    if "@" not in phone:
        return f"{phone}@s.whatsapp.net"
    return phone


def _build_jid(phone: str) -> Any:
    """Convert a phone number to a neonize JID protobuf."""
    from roomkit.sources.neonize import WhatsAppPersonalSourceProvider

    return WhatsAppPersonalSourceProvider._parse_jid(_build_jid_str(phone))


class _PartlySentError(Exception):
    """A composite's media failed once the messages *sent* went out."""

    def __init__(self, error: Exception, sent: list[ProviderResult]) -> None:
        super().__init__(str(error))
        self.sent = sent


def _message_id(resp: Any) -> str | None:
    """The id of the message neonize answered *resp* for, if any."""
    return (getattr(resp, "ID", "") if resp else "") or None


def _sent(resp: Any) -> ProviderResult:
    """The message neonize answered *resp* for, as sent."""
    return ProviderResult(success=True, provider_message_id=_message_id(resp))


def _location_message(content: LocationContent) -> Any:
    """A WhatsApp location message: neonize has no send_location of its own."""
    from neonize.proto.waE2E.WAWebProtobufsE2E_pb2 import LocationMessage, Message

    location = LocationMessage(
        degreesLatitude=content.latitude, degreesLongitude=content.longitude
    )
    if content.label:
        location.name = content.label
    if content.address:
        location.address = content.address
    return Message(locationMessage=location)


async def _send_audio(client: Any, jid: Any, url: str | bytes, *, ptt: bool = True) -> Any:
    """Send audio with the correct mimetype for WhatsApp.

    Neonize's ``build_audio_message`` uses ``python-magic`` to detect the
    mimetype, which returns ``"audio/ogg"`` for OGG Opus files.  WhatsApp
    requires the full ``"audio/ogg; codecs=opus"`` to accept voice messages,
    so we build the message normally then patch the mimetype before sending.
    """
    msg = await client.build_audio_message(url, ptt=ptt)
    if msg.audioMessage.mimetype == "audio/ogg":
        msg.audioMessage.mimetype = "audio/ogg; codecs=opus"
    return await client.send_message(jid, msg)


class WhatsAppPersonalProvider(WhatsAppProvider):
    """Outbound WhatsApp delivery via a shared neonize source.

    The provider delegates all sends to the neonize client owned by the
    paired ``WhatsAppPersonalSourceProvider``.  It does **not** manage
    client lifecycle — that responsibility stays with the source.
    """

    def __init__(self, source: WhatsAppPersonalSourceProvider) -> None:
        self._source = source
        self.on_sent: Callable[[str, str], Any] | None = None
        """Called with ``(event_id, wa_msg_id)`` once for each message a send
        puts out, in the order they went out, whether the send went out
        whole or failed part way: a composite of three media makes three
        calls. A message neonize answered without an id is not reported. A
        coroutine it returns is awaited; an exception it raises is logged,
        and the next message is still reported."""

    @property
    def name(self) -> str:
        return "whatsapp-personal"

    async def send(self, event: RoomEvent, to: str) -> ProviderResult:
        """Send a message through the neonize client.

        Maps ``RoomEvent.content`` types to the appropriate neonize send
        method.
        """
        client = self._source.client
        if client is None or self._source.status != SourceStatus.CONNECTED:
            return ProviderResult(success=False, error="WhatsApp personal source not connected")

        jid = _build_jid(to)
        content = event.content

        try:
            t0 = time.monotonic()
            sent: list[ProviderResult]
            if isinstance(content, CompositeContent):
                sent = await self._send_composite(client, jid, content)
            elif isinstance(content, TextContent):
                sent = [_sent(await client.send_message(jid, content.body))]
            elif isinstance(content, MediaContent):
                sent = [_sent(await self._send_media(client, jid, content))]
            elif isinstance(content, AudioContent):
                ptt = "ogg" in (content.mime_type or "") or "opus" in (content.mime_type or "")
                source = _neonize_source(content.url)
                sent = [_sent(await _send_audio(client, jid, source, ptt=ptt))]
            elif isinstance(content, VideoContent):
                sent = [_sent(await client.send_video(jid, _neonize_source(content.url)))]
            elif isinstance(content, LocationContent):
                sent = [_sent(await client.send_message(jid, _location_message(content)))]
            else:
                return final_refusal(
                    f"Unsupported content type: {type(content).__name__}",
                    result_cls=ProviderResult,
                )
            send_ms = (time.monotonic() - t0) * 1000

            from roomkit.telemetry.noop import NoopTelemetryProvider

            _tel = getattr(self, "_telemetry", None) or NoopTelemetryProvider()
            _tel.record_metric(
                "roomkit.delivery.send_ms",
                send_ms,
                unit="ms",
                attributes={"provider": "WhatsAppPersonalProvider"},
            )

            await self._report_sent(event.id, sent)
            return sent[-1] if sent else ProviderResult(success=True)

        except Exception as exc:
            logger.error("Failed to send WhatsApp personal message: %s", exc)
            # Once a composite's first media went out the failure is final,
            # as a retry would send it again.
            sent = exc.sent if isinstance(exc, _PartlySentError) else []
            await self._report_sent(event.id, sent)
            return partly_sent(ProviderResult(success=False, error=str(exc)), sent)

    async def _report_sent(self, event_id: str, sent: list[ProviderResult]) -> None:
        """Tell :attr:`on_sent` of each message in *sent* that has an id."""
        if self.on_sent is None:
            return
        for message in sent:
            if not message.provider_message_id:
                continue
            try:
                result = self.on_sent(event_id, message.provider_message_id)
                if asyncio.iscoroutine(result):
                    await result
            except Exception:
                logger.debug("on_sent callback failed", exc_info=True)

    @staticmethod
    async def _send_media(client: Any, jid: Any, content: MediaContent) -> Any:
        """Send a single media part via the appropriate neonize method."""
        source = _neonize_source(content.url)
        mime = (content.mime_type or "").lower()
        if mime.startswith("image/"):
            return await client.send_image(jid, source, caption=content.caption or "")
        elif mime.startswith("video/"):
            return await client.send_video(jid, source, caption=content.caption or "")
        elif mime.startswith("audio/"):
            ptt = "ogg" in mime or "opus" in mime
            return await _send_audio(client, jid, source, ptt=ptt)
        else:
            return await client.send_document(
                jid,
                source,
                filename=content.filename or "file",
            )

    async def _send_composite(
        self, client: Any, jid: Any, content: CompositeContent
    ) -> list[ProviderResult]:
        """Send a CompositeContent — use text as caption on media when possible.
        The messages sent, in order."""
        text_parts = [p for p in content.parts if isinstance(p, TextContent)]
        media_parts = [p for p in content.parts if isinstance(p, MediaContent)]
        caption = text_parts[0].body if text_parts else ""
        if media_parts:
            return await self._send_media_parts(client, jid, media_parts, caption)
        if caption:
            return [_sent(await client.send_message(jid, caption))]
        return []

    async def _send_media_parts(
        self, client: Any, jid: Any, media_parts: list[MediaContent], caption: str
    ) -> list[ProviderResult]:
        """One message per media, *caption* on the first without its own;
        the messages sent, in order. A failure once one went out raises
        :class:`_PartlySentError`."""
        sent: list[ProviderResult] = []
        for media in media_parts:
            # Use text as caption on the first media part
            if caption and not media.caption:
                media = MediaContent(
                    url=media.url,
                    mime_type=media.mime_type,
                    caption=caption,
                    filename=getattr(media, "filename", None),
                )
                caption = ""  # only use caption once
            try:
                resp = await self._send_media(client, jid, media)
            except Exception as exc:
                if sent:
                    raise _PartlySentError(exc, sent) from exc
                raise
            sent.append(_sent(resp))
        return sent

    async def send_typing(self, to: str, *, is_typing: bool = True, media: str = "text") -> None:
        """Send a typing indicator to a WhatsApp chat.

        Args:
            to: Phone number or full JID.
            is_typing: ``True`` for composing, ``False`` for paused.
            media: ``"text"`` for typing or ``"audio"`` for recording.
        """
        # The source takes a JID string and parses it itself.
        jid = _build_jid_str(to)
        if is_typing:
            await self._source.send_composing(jid, media=media)
        else:
            await self._source.send_paused(jid)

    async def mark_read(
        self,
        message_ids: list[str],
        chat: str,
        sender: str,
    ) -> None:
        """Send read receipts (blue ticks) for messages.

        Args:
            message_ids: List of message IDs to mark as read.
            chat: Phone number or full JID of the chat.
            sender: Phone number or full JID of the sender.
        """
        await self._source.mark_read(
            message_ids,
            chat=_build_jid_str(chat),
            sender=_build_jid_str(sender),
        )

    async def send_reaction(
        self,
        chat: str,
        sender: str,
        message_id: str,
        emoji: str,
    ) -> None:
        """Send a reaction to a WhatsApp message.

        Args:
            chat: Chat JID of the conversation.
            sender: Sender JID of the message being reacted to.
            message_id: WhatsApp message ID to react to.
            emoji: Emoji reaction (empty string to remove).
        """
        await self._source.send_reaction(chat, sender, message_id, emoji)

    async def close(self) -> None:
        """No-op — the source owns the client lifecycle."""


def _neonize_source(url: str) -> str | bytes:
    """What neonize is handed for a media URL: a link with its scheme in lower
    case, a ``data:`` URI's bytes. Neonize fetches only ``^https?://`` and
    opens any other string as a local file, so a reference (RFC §6.4), which
    the application resolves itself, is refused here."""
    if is_link(url):
        return lowercase_scheme(url)
    if is_data_uri(url):
        return parse_data_uri(url)[1]
    raise ValueError(
        "WhatsApp personal cannot send a media reference: resolve it to a link "
        "or a data: URI before it reaches this channel"
    )
