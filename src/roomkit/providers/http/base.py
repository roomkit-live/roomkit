"""Abstract base class for HTTP providers."""

from __future__ import annotations

from abc import ABC, abstractmethod

from roomkit.models.delivery import ProviderResult
from roomkit.models.event import RoomEvent


class HTTPProvider(ABC):
    """Generic HTTP webhook delivery provider."""

    @property
    def name(self) -> str:
        """Provider name."""
        return self.__class__.__name__

    @abstractmethod
    async def send(self, event: RoomEvent, to: str) -> ProviderResult:
        """Send an event via HTTP webhook.

        Args:
            event: The room event to deliver.
            to: The recipient the channel's binding names (``recipient_id``);
                the provider posts to the URL it is configured with.

        Returns:
            Result with provider-specific delivery metadata.
        """
        ...

    async def close(self) -> None:  # noqa: B027
        """Release resources. Override in subclasses that hold connections."""
