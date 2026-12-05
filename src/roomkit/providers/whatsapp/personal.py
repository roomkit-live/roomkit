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
    DeleteContent,
    EditContent,
    EventContent,
    LocationContent,
    MediaContent,
    RichContent,
    RoomEvent,
    TextContent,
    VideoContent,
)
from roomkit.providers.http_errors import final_refusal, fully_sent, partly_sent
from roomkit.providers.utils import exception_text, parse_data_uri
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
    """A composite's part failed once the messages *sent* went out: it says
    what the part's failure says, or names its class where it says nothing."""

    def __init__(self, error: Exception, sent: list[ProviderResult]) -> None:
        super().__init__(exception_text(error))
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


def _text_message(text: str) -> Any:
    """A WhatsApp text message, as an edit's new content."""
    from neonize.proto.waE2E.WAWebProtobufsE2E_pb2 import Message

    return Message(conversation=text)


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

    @property
    def changes_by_provider_message_id(self) -> bool:
        """Edits with neonize's ``edit_message`` and deletes with its
        ``revoke_message`` (RFC Appendix A.4)."""
        return True

    async def send(self, event: RoomEvent, to: str) -> ProviderResult:
        """Send *event* through the neonize client, one message per content:
        a composite part by part, in order, each as that part alone is sent,
        a text never folded into a media's caption (RFC §6.6), a system
        message or a template as its text, a tool call left out; a rich
        text as its plain text. An edit or a delete changes the messages it
        names (:meth:`_change`).

        What it cannot send, nothing at all, a content of another kind
        alone or a media neonize cannot be handed, is refused before any
        message goes out. The result names the first message, and lists
        every one (``fully_sent``).
        """
        client = self._source.client
        if client is None or self._source.status != SourceStatus.CONNECTED:
            return ProviderResult(success=False, error="WhatsApp personal source not connected")
        if isinstance(event.content, EditContent | DeleteContent):
            return await self._change(client, to, event.content)
        if not isinstance(event.content, (*_SENDABLE, CompositeContent)):
            return final_refusal(
                f"Unsupported content type: {type(event.content).__name__}",
                result_cls=ProviderResult,
            )

        parts = _parts_of(event.content)
        refusal = _refusal_of(parts)
        if refusal is not None:
            return refusal
        jid = _build_jid(to)

        try:
            t0 = time.monotonic()
            sent = await self._send_parts(client, jid, parts)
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
            return fully_sent(sent)

        except Exception as exc:
            logger.error("Failed to send WhatsApp personal message: %s", exc)
            # Once a composite's first part went out the failure is final,
            # as a retry would send it again.
            sent = exc.sent if isinstance(exc, _PartlySentError) else []
            await self._report_sent(event.id, sent)
            return partly_sent(ProviderResult(success=False, error=exception_text(exc)), sent)

    async def _change(
        self, client: Any, to: str, change: EditContent | DeleteContent
    ) -> ProviderResult:
        """Change the messages of chat *to* that *change* names by
        WhatsApp's ids (RFC §6.6): an edit rewrites the one message a text
        was sent as with its new text; a delete revokes each message for
        everyone, as the account that sent it. Once one is revoked, a
        failure is final, as a retry would revoke it again. A change naming
        no message, or an edit of several or to anything but a text, is
        refused with ``unsupported_change``."""
        ids = change.target_provider_message_ids or []
        edits_one_text = (
            isinstance(change, EditContent)
            and len(ids) == 1
            and isinstance(change.new_content, TextContent)
        )
        if not edits_one_text and not (isinstance(change, DeleteContent) and ids):
            return final_refusal("unsupported_change", result_cls=ProviderResult)
        jid = _build_jid(to)
        revoked = 0
        try:
            if isinstance(change, EditContent) and isinstance(change.new_content, TextContent):
                await client.edit_message(jid, ids[0], _text_message(change.new_content.body))
            else:
                me = (await client.get_me()).JID
                for message_id in ids:
                    await client.revoke_message(jid, me, message_id)
                    revoked += 1
        except Exception as exc:
            logger.error("Failed to change WhatsApp personal message: %s", exc)
            failure = ProviderResult(success=False, error=exception_text(exc))
            if revoked:
                return failure.model_copy(update={"metadata": {"retryable": False}})
            return failure
        return ProviderResult(success=True, provider_message_id=ids[0])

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
                caption=content.caption or "",
                filename=content.filename or "file",
            )

    async def _send_parts(
        self, client: Any, jid: Any, parts: list[EventContent]
    ) -> list[ProviderResult]:
        """Send *parts* one message each, in order: the messages sent. A
        failure once one went out raises :class:`_PartlySentError`."""
        sent: list[ProviderResult] = []
        for part in parts:
            try:
                resp = await self._send_part(client, jid, part)
            except Exception as exc:
                if sent:
                    raise _PartlySentError(exc, sent) from exc
                raise
            sent.append(_sent(resp))
        return sent

    async def _send_part(self, client: Any, jid: Any, content: EventContent) -> Any:
        """Send one content, of a kind :func:`_refusal_of` lets through, as a
        message of its own: neonize's response."""
        if isinstance(content, TextContent):
            return await client.send_message(jid, content.body)
        if isinstance(content, RichContent):
            return await client.send_message(jid, content.plain_text or content.body)
        if isinstance(content, MediaContent):
            return await self._send_media(client, jid, content)
        if isinstance(content, AudioContent):
            ptt = "ogg" in (content.mime_type or "") or "opus" in (content.mime_type or "")
            return await _send_audio(client, jid, _neonize_source(content.url), ptt=ptt)
        if isinstance(content, VideoContent):
            return await client.send_video(jid, _neonize_source(content.url))
        if isinstance(content, LocationContent):
            return await client.send_message(jid, _location_message(content))
        # A composite's system message or template: its text.
        return await client.send_message(jid, _body_of(content))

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


# The contents neonize sends, each as a message of its own.
_SENDABLE = (TextContent, RichContent, MediaContent, AudioContent, VideoContent, LocationContent)


def _parts_of(content: EventContent) -> list[EventContent]:
    """The contents *content* is sent as, in order: itself, or a composite's
    parts, its own composites' included; a text with nothing to send left
    out. A part of another kind is sent as its text when it has one (a
    system message, a template) and left out when not (a tool call), as
    Telegram sends it."""
    if isinstance(content, CompositeContent):
        return [inner for part in content.parts for inner in _parts_of(part)]
    if isinstance(content, RichContent):
        return [content] if content.plain_text or content.body else []
    if isinstance(content, TextContent) or not isinstance(content, _SENDABLE):
        return [content] if _body_of(content) else []
    return [content]


def _body_of(content: EventContent) -> str:
    """The body a text, a system message or a template carries: any other
    content has none."""
    body = getattr(content, "body", None)
    return body if isinstance(body, str) else ""


def _refusal_of(parts: list[EventContent]) -> ProviderResult | None:
    """Why *parts* cannot be sent, found before any message goes out, so
    that a composite never stops halfway on it: nothing to send, or a media
    neonize cannot be handed (a reference, or a ``data:`` URI that does not
    decode, ``invalid_media`` as every transport names it). A retry would
    meet the same."""
    if not parts:
        return final_refusal("empty_message", result_cls=ProviderResult)
    for part in parts:
        if isinstance(part, MediaContent | AudioContent | VideoContent):
            try:
                _neonize_source(part.url)
            except ValueError as exc:
                error = "invalid_media" if is_data_uri(part.url) else str(exc)
                return final_refusal(error, result_cls=ProviderResult)
    return None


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
