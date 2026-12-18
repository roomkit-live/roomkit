"""iMessage delivery contract (RFC Appendix A.19)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from roomkit.models.delivery import ProviderResult
from roomkit.models.event import RoomEvent


class IMessageProvider(ABC):
    """Send messages to an existing iMessage conversation."""

    @property
    def name(self) -> str:
        """Provider name for telemetry and event sources."""
        return type(self).__name__

    @abstractmethod
    async def send(self, event: RoomEvent, to: str) -> ProviderResult:
        """Send to an opaque chat ID. Success means the provider accepted the send."""
        ...

    def verify_signature(self, payload: bytes, signature: str) -> bool:
        """Verify a signature against the original request bytes."""
        raise NotImplementedError(f"{self.name} does not support webhook signature verification")

    async def close(self) -> None:  # noqa: B027
        """Release any resources held by the provider."""
