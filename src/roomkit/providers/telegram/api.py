"""Compatibility facade for the native Telegram Bot API."""

from __future__ import annotations

import logging
from types import ModuleType
from typing import Any

from roomkit.models.delivery import ProviderResult
from roomkit.providers._native_delivery import delivery_module
from roomkit.providers.telegram.config import TelegramConfig

logger = logging.getLogger(__name__)


def _telegram() -> ModuleType:
    return delivery_module("telegram", "botapi", "Telegram")


class TelegramBotAPI:
    """Access Telegram's methods without registering a RoomKit channel.

    Install roomkit-providers for the native client. Configuration is read
    at construction. Rebuild the client after rotating the bot token.
    """

    _client_type = "TelegramBotAPI"

    def __init__(self, config: TelegramConfig) -> None:
        module = _telegram()
        fields = {name: getattr(config, name) for name in TelegramConfig.model_fields}
        build = getattr(module, self._client_type)
        self._delegate = build(module.TelegramConfig(**fields))
        self._closed = False

    def _client(self) -> Any:
        if self._closed:
            raise RuntimeError("Cannot send a request, as the client has been closed.")
        self._delegate._telemetry = getattr(self, "_telemetry", None)
        return self._delegate

    async def get_me(self) -> ProviderResult:
        """Identify the bot behind the token — ``getMe``.

        The call that tells a good token from a typo. A wrong one comes back
        ``telegram_401``; an unreachable Telegram as ``timeout`` or an
        ``http_*``. On success ``metadata["result"]`` holds the bot object —
        ``id``, ``username``, ``first_name``.
        """
        return await self._client().get_me()

    async def get_updates(self, *, limit: int = 100, offset: int | None = None) -> ProviderResult:
        """Pull pending updates — ``getUpdates``.

        Telegram delivers updates one way or the other, never both: this
        returns nothing at all while a webhook is registered. Its use is the
        moment before one is — reading who has already written to the bot.

        Args:
            limit: How many updates to take, at most 100.
            offset: Skip past updates below this id, confirming them as read.

        Returns:
            A result whose ``metadata["result"]`` is the list of raw updates.
        """
        return await self._client().get_updates(limit=limit, offset=offset)

    async def set_webhook(
        self,
        url: str,
        *,
        secret: str | None = None,
        allowed_updates: list[str] | None = None,
        drop_pending_updates: bool = False,
    ) -> ProviderResult:
        """Register the URL Telegram POSTs updates to — ``setWebhook``.

        Args:
            url: A public HTTPS URL. Telegram refuses anything else, and
                refuses a URL it cannot reach — both come back as a failed
                result whose ``metadata["description"]`` says which.
            secret: Echoed back on every request in the
                ``X-Telegram-Bot-Api-Secret-Token`` header, which
                :meth:`TelegramBotProvider.verify_signature` checks. When
                omitted, :attr:`TelegramConfig.webhook_secret` is used. A
                successfully registered explicit value becomes the value this
                provider verifies, so registration and verification cannot
                silently diverge. Without either value, any host that learns
                the URL can post updates to it.
            allowed_updates: The update kinds to receive. Telegram's own
                default omits some kinds entirely, so a consumer that wants
                ``callback_query`` must ask for it by name.
            drop_pending_updates: Discard what queued up while no webhook was
                registered, rather than delivering it all at once.
        """
        return await self._client().set_webhook(
            url,
            secret=secret,
            allowed_updates=allowed_updates,
            drop_pending_updates=drop_pending_updates,
        )

    async def delete_webhook(self, *, drop_pending_updates: bool = False) -> ProviderResult:
        """Stop Telegram POSTing updates — ``deleteWebhook``."""
        return await self._client().delete_webhook(drop_pending_updates=drop_pending_updates)

    async def leave_chat(self, chat_id: str) -> ProviderResult:
        """Leave a group, supergroup or channel — ``leaveChat``.

        The bot stops receiving that chat's updates. Being removed from a chat
        is the only way to stop them: a webhook is per-bot, not per-chat.
        """
        return await self._client().leave_chat(chat_id)

    async def send_message(self, chat_id: str, text: str) -> ProviderResult:
        """Send text as it stands — ``sendMessage``, no Markdown rendering.

        A room's outbound traffic goes through :meth:`TelegramBotProvider.send`,
        which renders a ``RoomEvent``. This is for text that is already final
        and belongs to no room — a connection confirmation, an acknowledgement.
        """
        return await self._client().send_message(chat_id, text)

    async def send_force_reply(self, chat_id: str, text: str) -> ProviderResult:
        """Send a message Telegram opens a reply box under — ``force_reply``.

        The answer arrives as an ordinary message carrying
        ``reply_to_message.message_id``. Matching that against the
        ``provider_message_id`` returned here is what ties an answer back to
        the question it answers.
        """
        return await self._client().send_force_reply(chat_id, text)

    async def send_chat_action(self, chat_id: str, action: str = "typing") -> ProviderResult:
        """Show a transient status such as "typing…" — ``sendChatAction``.

        Telegram clears it after about five seconds, or as soon as the bot
        sends a real message. Holding it up for a long generation therefore
        means re-sending it on a shorter cycle than that.
        """
        return await self._client().send_chat_action(chat_id, action)

    async def answer_callback_query(
        self, callback_query_id: str, text: str = ""
    ) -> ProviderResult:
        """Acknowledge an inline-button press — ``answerCallbackQuery``.

        Not optional: until it arrives the client keeps a spinner on the
        button. ``text``, when given, flashes to the user as a toast.
        """
        return await self._client().answer_callback_query(callback_query_id, text)

    async def edit_message_text(
        self,
        chat_id: str,
        message_id: int | str,
        text: str,
        *,
        reply_markup: dict[str, Any] | None = None,
    ) -> ProviderResult:
        """Rewrite a message already in the chat — ``editMessageText``.

        Args:
            chat_id: The chat holding the message.
            message_id: The message to rewrite.
            text: Its new text.
            reply_markup: Its new keyboard. Left alone when omitted;
                ``{"inline_keyboard": []}`` drops the buttons, which is how a
                settled prompt stops being clickable.
        """
        return await self._client().edit_message_text(
            chat_id, message_id, text, reply_markup=reply_markup
        )

    async def edit_message_reply_markup(
        self, chat_id: str, message_id: int | str, reply_markup: dict[str, Any]
    ) -> ProviderResult:
        """Replace a message's keyboard and nothing else — ``editMessageReplyMarkup``.

        What reflects a toggled selection back to the person who tapped it,
        without reprinting the message around it.
        """
        return await self._client().edit_message_reply_markup(chat_id, message_id, reply_markup)

    async def get_file(self, file_id: str) -> str | None:
        """Resolve an inbound ``file_id`` to a Bot API file path.

        The ``file_id`` arrives on an inbound update — both
        :func:`~roomkit.providers.telegram.webhook.parse_telegram_message` and
        :func:`~roomkit.providers.telegram.webhook.parse_telegram_webhook` put
        it in ``metadata["file_id"]`` for every media message. Pair the path
        this returns with :meth:`download_file` to get the bytes; the bot token
        needed for both lives here, not in the calling application.

        Telegram keeps the path valid for at least an hour, and refuses any
        file over 20 MB — the Bot API download ceiling — with a ``400``. An
        update carries ``metadata["file_size"]``, so a caller can tell which
        files are past that ceiling without spending the call.

        Args:
            file_id: Identifier from an inbound Telegram update.

        Returns:
            The file path to download, or None if Telegram refused the file or
            the call failed.
        """
        path = await self._client().get_file(file_id)
        if path is None:
            logger.warning("Telegram getFile failed")
        return path

    async def download_file(self, file_path: str) -> bytes | None:
        """Download the bytes behind a path returned by :meth:`get_file`.

        Args:
            file_path: Path returned by :meth:`get_file`.

        Returns:
            The file content, or None if the download failed. Files over the
            Bot API's 20 MB ceiling never get this far — :meth:`get_file`
            already returned None for them.
        """
        data = await self._client().download_file(file_path)
        if data is None:
            logger.warning("Telegram file download failed")
        return data

    async def close(self) -> None:
        """Release the client and refuse further network calls."""
        if not self._closed:
            self._closed = True
            await self._delegate.close()
