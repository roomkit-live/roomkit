"""Compatibility entry point for the Elastic Email provider."""

from __future__ import annotations

from importlib import import_module

from roomkit.models.delivery import ProviderResult
from roomkit.models.event import RoomEvent
from roomkit.providers.elasticemail.config import ElasticEmailConfig
from roomkit.providers.email.base import EmailProvider


class ElasticEmailProvider(EmailProvider):
    """Send email through the optional ``roomkit-providers`` package.

    New applications can use ``roomkit_providers.email.elasticemail.ElasticEmail``
    directly. This class keeps the original constructor and telemetry name.
    """

    def __init__(self, config: ElasticEmailConfig) -> None:
        # The 0.2.0 binding imports the SDK configuration during module loading.
        # Resolve it here so both import orders and SDK-only installs work.
        try:
            module = import_module("roomkit_providers.email.elasticemail")
        except ModuleNotFoundError as exc:
            if exc.name not in {
                "roomkit_providers",
                "roomkit_providers.email",
                "roomkit_providers.email.elasticemail",
            }:
                raise
            raise ImportError(
                "Elastic Email requires roomkit-providers. "
                "Run pip install 'roomkit-providers>=0.2.0'."
            ) from exc

        # The binding accepts exact configuration types. Only forward fields of
        # the public contract, even when an application subclasses the SDK model.
        fields = {name: getattr(config, name) for name in ElasticEmailConfig.model_fields}
        self._delegate = module.ElasticEmail(module.ElasticEmailConfig(**fields))

    async def send(
        self,
        event: RoomEvent,
        to: str,
        from_: str | None = None,
        subject: str | None = None,
    ) -> ProviderResult:
        """Deliver one event with the channel's current telemetry provider."""
        self._delegate._telemetry = getattr(self, "_telemetry", None)
        return await self._delegate.send(event, to, from_, subject)

    async def close(self) -> None:
        """Release the native provider's resources."""
        await self._delegate.close()
