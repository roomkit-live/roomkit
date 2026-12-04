"""Telegram Bot provider — turns a RoomEvent into a Telegram message.

The Bot API calls themselves live in
:class:`~roomkit.providers.telegram.api.TelegramBotAPI`, which this extends.
What is here is the translation: Markdown into Telegram entities, a
``RichContent``'s buttons into an inline keyboard, a ``MediaContent`` into the
send method its MIME type calls for.
"""

from __future__ import annotations

import hmac
import json
from typing import Any

from roomkit.models.delivery import ProviderResult
from roomkit.models.event import (
    AudioContent,
    LocationContent,
    MediaContent,
    RichContent,
    RoomEvent,
    VideoContent,
)
from roomkit.providers.http_errors import final_refusal, partly_sent
from roomkit.providers.telegram.api import TelegramBotAPI
from roomkit.providers.telegram.base import TelegramProvider
from roomkit.providers.utils import extract_event_text as _extract_event_text

# Code blocks with fewer lines than this stay inline as a monospace block;
# larger dumps are extracted to a file attachment by telegramify. Keeping the
# threshold high means ordinary snippets in a reply render inline rather than
# arriving as a download.
_CODE_BLOCK_FILE_LINES = 40


class TelegramBotProvider(TelegramBotAPI, TelegramProvider):
    """Send messages via the Telegram Bot API."""

    async def send(self, event: RoomEvent, to: str) -> ProviderResult:
        content = event.content
        if isinstance(content, LocationContent):
            return await self._send_location(to, content)
        if isinstance(content, VideoContent):
            return await self._send_video(to, content)
        if isinstance(content, AudioContent):
            return await self._send_audio(to, content)
        if isinstance(content, MediaContent):
            return await self._send_media(to, content)
        if isinstance(content, RichContent):
            return await self._send_rich(to, content)
        return await self._send_text(to, event)

    async def _send_text(self, to: str, event: RoomEvent) -> ProviderResult:
        text = self._extract_text(event)
        if not text:
            return final_refusal("empty_message", result_cls=ProviderResult)
        return await self._send_markdown(to, text)

    async def _send_rich(self, to: str, content: RichContent) -> ProviderResult:
        """Send rich text with an optional inline keyboard.

        ``content.buttons`` is a list of ``{"text", "callback_data"}`` (or
        ``{"text", "url"}``) dicts; each becomes a single-button row in
        Telegram's ``inline_keyboard``. Buttons missing both an action are
        dropped. Plain text falls back to ``body`` when ``plain_text`` is unset.
        """
        text = content.plain_text or content.body
        if not text:
            return final_refusal("empty_message", result_cls=ProviderResult)
        rendered, entities = self._render(text)
        payload: dict[str, Any] = {"chat_id": to, "text": rendered}
        if entities:
            payload["entities"] = entities
        keyboard = self._inline_keyboard(content.buttons)
        if keyboard:
            payload["reply_markup"] = {"inline_keyboard": keyboard}
        return await self._api_call("sendMessage", payload)

    async def _send_markdown(self, to: str, text: str) -> ProviderResult:
        """Render Markdown to Telegram formatting, then send (splitting if long).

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
            rich = await self._send_rich_message(to, text)
            if rich is not None:
                return rich
        boxes = await self._telegramify(text)
        if not boxes:
            return await self._api_call("sendMessage", {"chat_id": to, "text": text})
        sent: list[ProviderResult] = []
        for box in boxes:
            result = await self._send_box(to, box)
            if not result.success:
                return partly_sent(result, sent)
            sent.append(result)
        return ProviderResult(success=True, provider_message_id=_first_id(sent))

    async def _send_rich_message(self, to: str, text: str) -> ProviderResult | None:
        """Send via Bot API 10.1 ``sendRichMessage`` (native tables/headings).

        Returns ``None`` to signal the caller should fall back to entity
        formatting — when the converter is unavailable, conversion fails, or
        the very first send was answered with a refusal, any HTTP error
        status (a 5xx included, which RoomKit retries as a message not sent,
        RFC §6.7). Any other failure of the first send ends the send as it
        stands: a timeout or a lost connection, retryable, so a binding's
        retry policy may send the text again; an answer the provider cannot
        read, final. A later chunk's failure is final, the chunks before it
        named.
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
        sent: list[ProviderResult] = []
        for message in messages:
            result = await self._api_call(
                "sendRichMessage", {"chat_id": to, "rich_message": message.to_dict()}
            )
            if not result.success:
                if sent:
                    return partly_sent(result, sent)
                return None if self._was_refused(result) else result
            sent.append(result)
        return ProviderResult(success=True, provider_message_id=_first_id(sent))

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

    @staticmethod
    def _extract_text(event: RoomEvent) -> str:
        return _extract_event_text(event)


def _first_id(sent: list[ProviderResult]) -> str | None:
    """The id a send split into *sent* answers with: its first message's."""
    return next(
        (result.provider_message_id for result in sent if result.provider_message_id), None
    )
