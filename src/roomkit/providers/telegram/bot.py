"""Telegram Bot provider — turns a RoomEvent into a Telegram message.

The Bot API calls themselves live in
:class:`~roomkit.providers.telegram.api.TelegramBotAPI`, which this extends.
What is here is the translation: Markdown into Telegram entities, a
``RichContent``'s buttons into an inline keyboard, a ``MediaContent`` into the
send method its MIME type calls for, a ``CompositeContent`` into its parts'
messages, in order.
"""

from __future__ import annotations

import hmac
import json
from typing import Any

from roomkit._media import is_link
from roomkit.models.delivery import ProviderResult
from roomkit.models.event import (
    AudioContent,
    CompositeContent,
    EventContent,
    LocationContent,
    MediaContent,
    RichContent,
    RoomEvent,
    VideoContent,
)
from roomkit.providers.http_errors import final_refusal, partly_sent
from roomkit.providers.telegram.api import TelegramBotAPI
from roomkit.providers.telegram.base import TelegramProvider

# Code blocks with fewer lines than this stay inline as a monospace block;
# larger dumps are extracted to a file attachment by telegramify. Keeping the
# threshold high means ordinary snippets in a reply render inline rather than
# arriving as a download.
_CODE_BLOCK_FILE_LINES = 40


class TelegramBotProvider(TelegramBotAPI, TelegramProvider):
    """Send messages via the Telegram Bot API."""

    async def send(self, event: RoomEvent, to: str) -> ProviderResult:
        """Send *event* as one message or several, in order: a composite part
        by part, each as that part alone is sent; a long text split.

        Once one message went out, a failure is final and names the messages
        sent (``partly_sent``), as a retry would send them again. The result
        names the first message. Nothing to send is refused with
        ``empty_message``, and a media Telegram cannot fetch, a ``data:`` URI
        or a reference (RFC §6.4), with ``invalid_media``, before any message.
        """
        parts = [part for part in _parts_of(event.content) if _has_content(part)]
        if not parts:
            return final_refusal("empty_message", result_cls=ProviderResult)
        if any(_unfetchable(part) for part in parts):
            return final_refusal("invalid_media", result_cls=ProviderResult)
        sent: list[ProviderResult] = []
        for part in parts:
            failure = await self._send_part(to, part, sent)
            if failure is not None:
                return partly_sent(failure, sent)
        return ProviderResult(success=True, provider_message_id=_first_id(sent))

    async def _send_part(
        self, to: str, content: EventContent, sent: list[ProviderResult]
    ) -> ProviderResult | None:
        """Send *content*, one part of an event, each message that goes out
        appended to *sent*: the failure, or None."""
        if isinstance(content, LocationContent):
            result = await self._send_location(to, content)
        elif isinstance(content, VideoContent):
            result = await self._send_video(to, content)
        elif isinstance(content, AudioContent):
            result = await self._send_audio(to, content)
        elif isinstance(content, MediaContent):
            result = await self._send_media(to, content)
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

    async def _send_media(self, to: str, content: MediaContent) -> ProviderResult:
        mime = content.mime_type
        if mime.startswith("image/"):
            method = "sendPhoto"
            payload: dict[str, Any] = {
                "chat_id": to,
                "photo": content.url,
            }
            if content.caption:
                payload["caption"] = content.caption
        else:
            method = "sendDocument"
            payload = {
                "chat_id": to,
                "document": content.url,
            }
            if content.caption:
                payload["caption"] = content.caption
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

    async def _send_video(self, to: str, content: VideoContent) -> ProviderResult:
        payload: dict[str, Any] = {
            "chat_id": to,
            "video": content.url,
        }
        return await self._api_call("sendVideo", payload)

    async def _send_audio(self, to: str, content: AudioContent) -> ProviderResult:
        payload: dict[str, Any] = {
            "chat_id": to,
            "audio": content.url,
        }
        return await self._api_call("sendAudio", payload)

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


def _unfetchable(content: EventContent) -> bool:
    """Whether *content* is a media whose URL Telegram cannot fetch: it is
    handed the URL as it is, and fetches only an http(s) link."""
    media = MediaContent | VideoContent | AudioContent
    return isinstance(content, media) and not is_link(content.url)


def _kept(result: ProviderResult, sent: list[ProviderResult]) -> ProviderResult | None:
    """*result*'s failure, or None once it is appended to *sent*."""
    if not result.success:
        return result
    sent.append(result)
    return None


def _first_id(sent: list[ProviderResult]) -> str | None:
    """The id a send split into *sent* answers with: its first message's."""
    return next(
        (result.provider_message_id for result in sent if result.provider_message_id), None
    )
