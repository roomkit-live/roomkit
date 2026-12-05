"""Abstract base class for Telegram providers."""

from __future__ import annotations

from abc import ABC, abstractmethod

from roomkit.models.delivery import ProviderResult
from roomkit.models.event import RoomEvent


class TelegramProvider(ABC):
    """Telegram Bot delivery provider."""

    @property
    def name(self) -> str:
        """Provider name."""
        return self.__class__.__name__

    @property
    def changes_by_provider_message_id(self) -> bool:
        """Whether :meth:`send` edits and deletes a message it sent, by the
        ids Telegram gave it (RFC §6.6, Appendix A.13): an ``EditContent``
        or a ``DeleteContent`` naming them in
        ``target_provider_message_ids``. ``TelegramChannel`` then declares
        edits and deletes on its bindings; without it, a change reaches the
        chat as its text form."""
        return False

    @abstractmethod
    async def send(self, event: RoomEvent, to: str) -> ProviderResult:
        """Send a Telegram message.

        Args:
            event: The room event containing the message content.
            to: Recipient Telegram chat ID.

        Returns:
            Result with provider-specific delivery metadata.
        """
        ...

    def verify_signature(
        self,
        payload: bytes,
        signature: str,
    ) -> bool:
        """Verify that a webhook request was sent by Telegram.

        Args:
            payload: Raw request body bytes (unused — Telegram uses a
                shared secret token, not payload signing).
            signature: Value of the ``X-Telegram-Bot-Api-Secret-Token`` header.

        Returns:
            True if the signature matches the configured webhook secret.

        Raises:
            NotImplementedError: If the provider does not support signature
                verification.
        """
        raise NotImplementedError(f"{self.name} does not support webhook signature verification")

    async def close(self) -> None:  # noqa: B027
        """Release resources. Override in subclasses that hold connections."""
