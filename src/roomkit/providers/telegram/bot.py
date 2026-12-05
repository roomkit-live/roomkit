"""Telegram Bot provider — turns a RoomEvent into a Telegram message.

The Bot API calls themselves live in
:class:`~roomkit.providers.telegram.api.TelegramBotAPI`, which this extends.
What is here is the translation: Markdown into Telegram entities, a
``RichContent``'s buttons into an inline keyboard, a ``MediaContent`` into the
send method its MIME type calls for, a ``CompositeContent`` into its parts'
messages, in order. A media linked by an http(s) URL is fetched by Telegram;
a ``data:`` URI's bytes are uploaded with the message (``multipart/form-data``).
"""

from __future__ import annotations

import hmac
import json
import re
from typing import Any

from roomkit._media import is_link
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
from roomkit.providers._timed_out_changes import TimedOutChanges
from roomkit.providers.http_errors import final_refusal, fully_sent, partly_sent
from roomkit.providers.telegram.api import TelegramBotAPI
from roomkit.providers.telegram.base import TelegramProvider
from roomkit.providers.telegram.config import TelegramConfig
from roomkit.providers.utils import parse_data_uri

# Code blocks with fewer lines than this stay inline as a monospace block;
# larger dumps are extracted to a file attachment by telegramify. Keeping the
# threshold high means ordinary snippets in a reply render inline rather than
# arriving as a download.
_CODE_BLOCK_FILE_LINES = 40

# What a form part's header cannot hold, as httpx2 refuses it: a control
# character but a tab.
_HEADER_CONTROL = re.compile(r"[\x00-\x08\x0a-\x1f\x7f]")

# The contents Telegram is sent as a file, linked or uploaded: a picture or
# a document, a video, an audio (_method_of names the method).
_FileContent = MediaContent | VideoContent | AudioContent

# The most messages one deleteMessages call takes.
_DELETE_BATCH = 100

# What Telegram's Bot API server answers a change already made
# (tdlib/telegram-bot-api, Client.cpp): an edit to the text the message holds
# (MESSAGE_NOT_MODIFIED), and a delete of a message it cannot find (the check
# of "message to delete"). deleteMessages skips a message it cannot find.
_NOT_MODIFIED = "Bad Request: message is not modified"
_NOT_FOUND = "Bad Request: message to delete not found"


class TelegramBotProvider(TelegramBotAPI, TelegramProvider):
    """Send messages via the Telegram Bot API."""

    @property
    def changes_by_provider_message_id(self) -> bool:
        """Edits with ``editMessageText`` and deletes with
        ``deleteMessage`` or ``deleteMessages`` (RFC Appendix A.13)."""
        return True

    def __init__(self, config: TelegramConfig) -> None:
        super().__init__(config)
        self._timed_out = TimedOutChanges()

    async def send(self, event: RoomEvent, to: str) -> ProviderResult:
        """Send *event* as one message or several, in order: a composite part
        by part, each as that part alone is sent; a long text split.

        Once one message went out, a failure is final and names the messages
        sent (``partly_sent``), as a retry would send them again. The result
        names the first message, and lists every one (``fully_sent``).
        Nothing to send is refused with ``empty_message``, and a media that
        is neither an http(s) link nor a ``data:`` URI it can upload
        (:func:`_upload_of`), a reference (RFC §6.4) among them, with
        ``invalid_media``, before any message. An edit or a delete changes
        the messages it names (:meth:`_change`).
        """
        if isinstance(event.content, EditContent | DeleteContent):
            return await self._retried_change(to, event.content, event.id)
        parts = [part for part in _parts_of(event.content) if _has_content(part)]
        if not parts:
            return final_refusal("empty_message", result_cls=ProviderResult)
        try:
            uploads = [_upload_of(part) for part in parts]
        except ValueError:
            return final_refusal("invalid_media", result_cls=ProviderResult)
        sent: list[ProviderResult] = []
        for part, upload in zip(parts, uploads, strict=True):
            failure = await self._send_part(to, part, upload, sent)
            if failure is not None:
                return partly_sent(failure, sent)
        return fully_sent(sent)

    async def _retried_change(
        self, to: str, change: EditContent | DeleteContent, event_id: str
    ) -> ProviderResult:
        """Make *change* (:meth:`_change`), the change of event *event_id*
        to chat *to*. When this try retries one to that chat that timed out,
        Telegram's answer to a change already made is its success (HITL
        27ccc950)."""
        retried = self._timed_out.retried(to, event_id)
        result = await self._change(to, change)
        if result.error == "timeout":
            self._timed_out.timed_out(to, event_id)
        elif retried and _already_made(change, result):
            ids = change.target_provider_message_ids or []
            return ProviderResult(success=True, provider_message_id=ids[0])
        return result

    async def _change(self, to: str, change: EditContent | DeleteContent) -> ProviderResult:
        """Change the messages of chat *to* that *change* names by
        Telegram's ids (RFC §6.6): an edit rewrites the one message a text
        was sent as with its new text, ``editMessageText``; a delete removes
        every message, ``deleteMessage`` for one, ``deleteMessages`` for
        several. A change naming no message, or an edit of several or to
        anything but a text, is refused with ``unsupported_change``."""
        ids = change.target_provider_message_ids or []
        if isinstance(change, DeleteContent) and ids:
            return await self._delete(to, ids)
        edits_one_text = (
            isinstance(change, EditContent)
            and len(ids) == 1
            and isinstance(change.new_content, TextContent)
        )
        if not edits_one_text:
            return final_refusal("unsupported_change", result_cls=ProviderResult)
        rendered, entities = self._render(change.new_content.body)
        payload: dict[str, Any] = {
            "chat_id": to,
            "message_id": _message_id(ids[0]),
            "text": rendered,
        }
        if entities:
            payload["entities"] = entities
        return await self._api_call("editMessageText", payload)

    async def _delete(self, to: str, ids: list[str]) -> ProviderResult:
        """Delete the messages *ids* of chat *to*, the first's id naming the
        result. ``deleteMessages`` skips a message Telegram cannot find, so
        a retry deletes what is left."""
        if len(ids) == 1:
            calls = [("deleteMessage", {"chat_id": to, "message_id": _message_id(ids[0])})]
        else:
            calls = [
                (
                    "deleteMessages",
                    {
                        "chat_id": to,
                        "message_ids": [_message_id(id_) for id_ in ids[i : i + _DELETE_BATCH]],
                    },
                )
                for i in range(0, len(ids), _DELETE_BATCH)
            ]
        for method, payload in calls:
            result = await self._api_call(method, payload)
            if not result.success:
                return result
        return ProviderResult(success=True, provider_message_id=ids[0])

    async def _send_part(
        self,
        to: str,
        content: EventContent,
        upload: tuple[str, bytes, str] | None,
        sent: list[ProviderResult],
    ) -> ProviderResult | None:
        """Send *content*, one part of an event, a media's *upload* where it
        has one, each message that goes out appended to *sent*: the failure,
        or None."""
        if isinstance(content, LocationContent):
            result = await self._send_location(to, content)
        elif isinstance(content, _FileContent):
            result = await self._send_file(to, content, upload)
        elif isinstance(content, RichContent):
            result = await self._send_rich(to, content)
        else:
            return await self._send_markdown(to, _body_of(content), sent)
        return _kept(result, sent)

    async def _send_rich(self, to: str, content: RichContent) -> ProviderResult:
        """Send rich text with an optional inline keyboard.

        ``content.buttons`` is a list of ``{"text", "callback_data"}`` (or
        ``{"text", "url"}``) dicts; each becomes a single-button row in
        Telegram's ``inline_keyboard``. Buttons missing both an action are
        dropped. Plain text falls back to ``body`` when ``plain_text`` is unset.
        """
        rendered, entities = self._render(content.plain_text or content.body)
        payload: dict[str, Any] = {"chat_id": to, "text": rendered}
        if entities:
            payload["entities"] = entities
        keyboard = self._inline_keyboard(content.buttons)
        if keyboard:
            payload["reply_markup"] = {"inline_keyboard": keyboard}
        return await self._api_call("sendMessage", payload)

    async def _send_markdown(
        self, to: str, text: str, sent: list[ProviderResult]
    ) -> ProviderResult | None:
        """Render Markdown to Telegram formatting, then send (splitting if
        long), each message that goes out appended to *sent*: the failure, or
        None.

        The model emits CommonMark — headings, tables, ``---`` — none of which
        Telegram renders natively. ``telegramify`` translates them into message
        entities (headings to bold, tables to a monospace ``pre`` block) and
        splits past Telegram's 4096-character ceiling. Entities ride on the
        rendered text, so Telegram never re-parses and can't reject on an
        unescaped character. When the formatter is unavailable or conversion
        fails, the raw text is sent unformatted so a message is never dropped.

        With ``config.rich_messages`` the send is attempted as a Bot API 10.1
        Rich Message first (native tables/headings); when Telegram refuses the
        first one, the send falls through to the entity path below.
        """
        if self._config.rich_messages:
            rich = await self._send_rich_message(to, text, sent)
            if rich is not None:
                return None if rich.success else rich
        boxes = await self._telegramify(text)
        if not boxes:
            return _kept(await self._api_call("sendMessage", {"chat_id": to, "text": text}), sent)
        for box in boxes:
            failure = _kept(await self._send_box(to, box), sent)
            if failure is not None:
                return failure
        return None

    async def _send_rich_message(
        self, to: str, text: str, sent: list[ProviderResult]
    ) -> ProviderResult | None:
        """Send via Bot API 10.1 ``sendRichMessage`` (native tables/headings),
        each message that goes out appended to *sent*.

        Returns ``None`` to signal the caller should fall back to entity
        formatting — when the converter is unavailable, conversion fails, or
        the very first send was answered with a refusal, any HTTP error
        status (a 5xx included, which RoomKit retries as a message not sent,
        RFC §6.7). Any other failure of the first send is returned as it
        stands: a timeout or a lost connection, retryable, so a binding's
        retry policy may send the text again; an answer the provider cannot
        read, final. A later chunk's failure is returned too, so that neither
        the fallback nor a retry sends again what reached the chat; once
        every chunk went out, a success.
        """
        try:
            from telegramify_markdown import telegramify_rich
        except ImportError:
            return None
        try:
            messages = telegramify_rich(text)
        except Exception:
            return None
        if not messages:
            return None
        for index, message in enumerate(messages):
            result = await self._api_call(
                "sendRichMessage", {"chat_id": to, "rich_message": message.to_dict()}
            )
            if not result.success:
                if index or not self._was_refused(result):
                    return result
                return None
            sent.append(result)
        return ProviderResult(success=True)

    @staticmethod
    async def _telegramify(text: str) -> list[Any] | None:
        """Convert Markdown into Telegram message boxes, or None if unavailable."""
        try:
            from telegramify_markdown import telegramify
        except ImportError:
            return None
        try:
            return await telegramify(
                text, render_mermaid=False, min_file_lines=_CODE_BLOCK_FILE_LINES
            )
        except Exception:
            return None

    async def _send_box(self, to: str, box: Any) -> ProviderResult:
        kind = getattr(box.content_type, "value", "text")
        if kind == "photo":
            return await self._send_box_media("sendPhoto", "photo", to, box)
        if kind == "file":
            return await self._send_box_media("sendDocument", "document", to, box)
        payload: dict[str, Any] = {"chat_id": to, "text": box.text}
        entities = self._dump_entities(box.entities)
        if entities:
            payload["entities"] = entities
        return await self._api_call("sendMessage", payload)

    async def _send_box_media(self, method: str, field: str, to: str, box: Any) -> ProviderResult:
        data: dict[str, Any] = {"chat_id": to}
        if box.caption_text:
            data["caption"] = box.caption_text
            entities = self._dump_entities(box.caption_entities)
            if entities:
                data["caption_entities"] = json.dumps(entities)
        return await self._api_upload(method, data, {field: (box.file_name, box.file_data)})

    @staticmethod
    def _render(text: str) -> tuple[str, list[dict[str, Any]]]:
        """Render Markdown to ``(text, entities)`` for one message, or passthrough.

        Entities reference offsets in the *rendered* text, so callers must send
        the returned text, not the original. Falls back to the raw text with no
        entities when the formatter is unavailable or conversion fails.
        """
        try:
            from telegramify_markdown import convert
        except ImportError:
            return text, []
        try:
            rendered, entities = convert(text)
            return rendered, TelegramBotProvider._dump_entities(entities)
        except Exception:
            return text, []

    @staticmethod
    def _dump_entities(entities: Any) -> list[dict[str, Any]]:
        return [e.to_dict() for e in entities or []]

    @staticmethod
    def _inline_keyboard(buttons: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        rows: list[list[dict[str, Any]]] = []
        for b in buttons:
            if not isinstance(b, dict) or not b.get("text"):
                continue
            btn: dict[str, Any] = {"text": b["text"]}
            if b.get("callback_data"):
                btn["callback_data"] = b["callback_data"]
            elif b.get("url"):
                btn["url"] = b["url"]
            else:
                continue
            rows.append([btn])
        return rows

    async def _send_file(
        self, to: str, content: _FileContent, upload: tuple[str, bytes, str] | None
    ) -> ProviderResult:
        """Send a media by the method its kind calls for (:func:`_method_of`):
        its link for Telegram to fetch, or its *upload*, the file of the
        method's field in a ``multipart/form-data`` request; a picture's or a
        document's caption with it."""
        method, field = _method_of(content)
        caption = content.caption if isinstance(content, MediaContent) else None
        if upload is not None:
            data: dict[str, Any] = {"chat_id": to}
            if caption:
                data["caption"] = caption
            return await self._api_upload(method, data, {field: upload})
        payload: dict[str, Any] = {"chat_id": to, field: content.url}
        if caption:
            payload["caption"] = caption
        return await self._api_call(method, payload)

    async def _send_location(self, to: str, content: LocationContent) -> ProviderResult:
        return await self._api_call(
            "sendLocation",
            {
                "chat_id": to,
                "latitude": content.latitude,
                "longitude": content.longitude,
            },
        )

    def verify_signature(
        self,
        payload: bytes,
        signature: str,
    ) -> bool:
        """Verify a Telegram webhook secret token.

        Telegram's ``setWebhook`` accepts a ``secret_token`` parameter.
        On each webhook request Telegram sends the token in the
        ``X-Telegram-Bot-Api-Secret-Token`` header.  Verification is a
        constant-time comparison of that header value against the
        secret most recently accepted by :meth:`set_webhook`, initially
        :attr:`TelegramConfig.webhook_secret`.

        Args:
            payload: Raw request body bytes (unused).
            signature: Value of the ``X-Telegram-Bot-Api-Secret-Token`` header.

        Returns:
            True if the token matches, False otherwise.

        Raises:
            ValueError: If no webhook secret was configured or registered.
        """
        if not self._webhook_secret:
            raise ValueError(
                "webhook_secret must be configured or registered for signature verification"
            )
        return hmac.compare_digest(
            signature,
            self._webhook_secret,
        )


def _parts_of(content: EventContent) -> list[EventContent]:
    """The contents *content* is sent as, in order: itself, or a composite's
    parts, its own composites' included."""
    if isinstance(content, CompositeContent):
        return [inner for part in content.parts for inner in _parts_of(part)]
    return [content]


def _body_of(content: EventContent) -> str:
    """The body a text, a system message or a template carries, as
    ``extract_event_text`` reads an event's: any other content has none."""
    body = getattr(content, "body", None)
    return body if isinstance(body, str) else ""


def _has_content(content: EventContent) -> bool:
    """Whether *content* sends a message: a media, a place, or a text."""
    if isinstance(content, LocationContent | VideoContent | AudioContent | MediaContent):
        return True
    if isinstance(content, RichContent):
        return bool(content.plain_text or content.body)
    return bool(_body_of(content))


def _method_of(content: _FileContent) -> tuple[str, str]:
    """The Bot API method that sends *content*, and the field it takes the
    media in: a video, an audio, a picture by its MIME type, else a
    document."""
    if isinstance(content, VideoContent):
        return "sendVideo", "video"
    if isinstance(content, AudioContent):
        return "sendAudio", "audio"
    if content.mime_type.startswith("image/"):
        return "sendPhoto", "photo"
    return "sendDocument", "document"


def _upload_of(content: EventContent) -> tuple[str, bytes, str] | None:
    """The file *content* is uploaded as, its name, bytes and media type,
    as Messenger uploads one: None for a content that is no media, or a
    media Telegram fetches by its http(s) link. A ``data:`` URI's bytes are
    uploaded under the media's name or ``attachment.<subtype>``, typed as
    the URI says, else as the media's type.

    Raises:
        ValueError: *content* is a reference (RFC §6.4), which Telegram
            cannot fetch; its ``data:`` URI does not decode; or the media
            type it is uploaded as holds a control character.
    """
    if not isinstance(content, _FileContent) or is_link(content.url):
        return None
    # Any other URL is a data: URI or a reference, which parse_data_uri refuses.
    mime_type, data = parse_data_uri(content.url, fallback_mime=content.mime_type)
    if _HEADER_CONTROL.search(mime_type):
        raise ValueError("a media type holding a control character")
    filename = content.filename if isinstance(content, MediaContent) else None
    name = filename or f"attachment.{mime_type.partition('/')[2] or 'bin'}"
    return name, data, mime_type


def _already_made(change: EditContent | DeleteContent, result: ProviderResult) -> bool:
    """Whether *result* is Telegram's answer to *change* already made: an
    edit's "message is not modified", a delete of one message's "message to
    delete not found"."""
    if result.error != "telegram_400":
        return False
    description = result.metadata.get("description")
    if not isinstance(description, str):
        return False
    if isinstance(change, EditContent):
        return description.startswith(_NOT_MODIFIED)
    return len(change.target_provider_message_ids or []) == 1 and description == _NOT_FOUND


def _message_id(provider_message_id: str) -> int | str:
    """A message id as the Bot API takes it, an integer, from the text the
    delivery kept; any other text is handed on as it is."""
    return int(provider_message_id) if provider_message_id.isdigit() else provider_message_id


def _kept(result: ProviderResult, sent: list[ProviderResult]) -> ProviderResult | None:
    """*result*'s failure, or None once it is appended to *sent*."""
    if not result.success:
        return result
    sent.append(result)
    return None
